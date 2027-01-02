use vgo_core::{Analysis, Color, Phase, Position};

use super::{GumbelConfig, SearchConfig, SearchStats};
use crate::{
    Action, Candidate, CandidateSequence, CandidateSource, Evaluation, EvaluationError, Evaluator,
    FineGrid,
};

/// In [`Node::child_cells`], a child with no cell, which is what a pass is.
const NO_CELL: u32 = u32::MAX;

pub(super) struct Child {
    pub(super) candidate: Candidate,
    /// The rules refused this move, so it is not selectable.
    ///
    /// Marked rather than removed. `Descent` records a path as child *indices*
    /// and `back_up` replays it later, so with leaf batching several paths are
    /// outstanding at once -- removing a child shifts every index recorded after
    /// it and the replay walks off the end of a shorter vector. Marking keeps
    /// indices stable for the life of the node.
    pub(super) refused: bool,
    pub(super) policy_logit: f64,
    pub(super) prior: f64,
    /// Sampling probability beta = P_coarse * P_fine for coarse->fine candidates,
    /// or None for legacy (quasi-random) candidates. Recorded for the
    /// Sampled-AlphaZero importance correction on the policy target.
    pub(super) beta: Option<f64>,
    /// IID proposal multiplicity for coarse-to-fine placement candidates.
    /// Legacy candidates and pass use 0.
    pub(super) proposal_count: u32,
    pub(super) visits: u32,
    /// Pending descents that have selected this child but whose evaluation has
    /// not returned yet. Deliberately separate from `visits` rather than folded
    /// into it: the progressive-widening budget and the replay visit target both
    /// read `visits` and must see only completed simulations, while PUCT must see
    /// the in-flight ones so concurrent descents spread out instead of stacking
    /// on the same branch.
    pub(super) virtual_visits: u32,
    pub(super) black_value_sum: f64,
    pub(super) node: Option<Box<Node>>,
}

impl Child {
    fn fresh(candidate: Candidate, policy_logit: f64) -> Self {
        Self {
            candidate,
            refused: false,
            policy_logit,
            prior: 0.0,
            beta: None,
            proposal_count: 0,
            visits: 0,
            virtual_visits: 0,
            black_value_sum: 0.0,
            node: None,
        }
    }

    /// Simulations started through this child, finished or still in flight.
    fn started(&self) -> u32 {
        self.visits + self.virtual_visits
    }

    pub(super) fn black_value(&self) -> f64 {
        if self.visits == 0 {
            0.0
        } else {
            self.black_value_sum / f64::from(self.visits)
        }
    }
}

pub(crate) struct Node {
    pub(super) position: Position,
    pub(super) visits: u32,
    /// In-flight descents through this node; see `Child::virtual_visits`.
    pub(super) virtual_visits: u32,
    pub(super) children: Vec<Child>,
    /// Each child's fine-grid cell, or [`NO_CELL`], in `children` order. Kept as
    /// integers because a sampled move is checked against every child, on nodes
    /// with hundreds of them, and comparing points cost 10% of all generation.
    child_cells: Vec<u32>,
    /// The legacy sequence is comparatively expensive to construct because it
    /// enumerates legal vertices. Dense spatial policies never use it, so build
    /// it only if coarse-to-fine sampling is unavailable.
    pub(super) candidates: Option<CandidateSequence>,
    pub(super) candidates_exhausted: bool,
    pub(super) terminal_black_value: Option<f64>,
    pub(super) evaluation: Option<Evaluation>,
    pub(super) match_seed: u64,
    /// Counter-based RNG state for coarse-to-fine candidate sampling, seeded from
    /// the match seed and this node's position so sampling is deterministic per
    /// (match, position) yet advances across widening calls.
    pub(super) sample_rng: u64,
    /// Cumulative number of coarse-to-fine placement proposals drawn at this node.
    pub(super) proposal_draws: usize,
    /// Highest visit-count coarse proposal budget already serviced. `None` means
    /// the policy has not yet confirmed that it exposes a spatial fine grid.
    pub(super) coarse_budget: Option<usize>,
    /// Building a fine grid computes legality for every policy cell. Cache both
    /// success and absence so progressive widening never repeats that work.
    pub(super) fine_grid: FineGridCache,
    /// Whether this node is the search root. Only the root takes exploration
    /// noise, so the flag has to survive being moved into the tree.
    pub(super) is_root: bool,
    /// The root's Gumbel state, once it has drawn its moves. Boxed so every
    /// other node pays one pointer for it.
    pub(super) gumbel: Option<Box<GumbelRoot>>,
}

/// What a Gumbel root keeps between simulations.
pub(super) struct GumbelRoot {
    pub(super) claimed_pass: bool,
    /// `g + logit` for each child the root considers, aligned with `children`,
    /// or `None` for a fallback. Only pass is eligible on a proven win.
    scores: Vec<Option<f64>>,
    /// Sequential Halving's visit target for each simulation, by index.
    schedule: Vec<u32>,
}

/// Seeds the Gumbel draw apart from candidate sampling at the same node.
const GUMBEL_STREAM: u64 = 0x6a09_e667_f3bc_c908;

/// The visit count Sequential Halving wants the next simulation to raise, for
/// each simulation in turn: `mctx`'s `get_sequence_of_considered_visits`.
///
/// Each phase visits every surviving move the same number of times, about
/// `simulations / (log2(m) * survivors)`, then keeps the better half. A
/// simulation goes to the best-scoring move whose count equals its entry, so
/// the halving needs no list of survivors: a dropped move simply never has the
/// count that is asked for again.
pub(super) fn considered_visit_schedule(considered: usize, simulations: u32) -> Vec<u32> {
    let total = simulations as usize;
    if considered <= 1 {
        return (0..simulations).collect();
    }
    let phases = (considered as f64).log2().ceil() as usize;
    let mut schedule = Vec::with_capacity(total);
    let mut visits = vec![0_u32; considered];
    let mut survivors = considered;
    while schedule.len() < total {
        let rounds = (total / (phases * survivors)).max(1);
        for _ in 0..rounds {
            schedule.extend_from_slice(&visits[..survivors]);
            for count in &mut visits[..survivors] {
                *count += 1;
            }
        }
        survivors = (survivors / 2).max(2);
    }
    schedule.truncate(total);
    schedule
}

pub(super) enum FineGridCache {
    Uninitialized,
    Unavailable,
    Ready(FineGrid),
}

impl Node {
    pub(crate) fn memory_usage(&self) -> crate::TreeMemory {
        fn visit(node: &Node, counter: &mut crate::memory::MemoryCounter) {
            counter.report.nodes += 1;
            counter.report.node_bytes += size_of::<Node>();
            counter.report.edge_capacity_bytes += node.children.capacity() * size_of::<Child>()
                + node.child_cells.capacity() * size_of::<u32>();
            counter.report.position_bytes += std::mem::size_of_val(node.position.stones());
            if let Some(candidates) = &node.candidates {
                counter.report.sampling_bytes +=
                    size_of::<CandidateSequence>() + candidates.payload_bytes();
            }
            if let Some(evaluation) = &node.evaluation {
                evaluation.account_memory(counter);
            }
            if let FineGridCache::Ready(grid) = &node.fine_grid {
                grid.account_memory(counter);
            }
            for child in &node.children {
                if let Some(node) = &child.node {
                    visit(node, counter);
                }
            }
        }
        let mut counter = crate::memory::MemoryCounter::default();
        visit(self, &mut counter);
        counter.report
    }
    /// Build a node whose evaluation was already computed elsewhere.
    ///
    /// The batched path evaluates a round of leaves together, so by the time a
    /// node is constructed its evaluation exists. Finished positions are built
    /// with `terminal` and never reach an evaluator.
    pub(crate) fn from_evaluation(
        position: Position,
        evaluation: Evaluation,
        match_seed: u64,
    ) -> Self {
        debug_assert_eq!(position.phase(), Phase::Playing);
        let sample_rng =
            crate::candidates::splitmix64(match_seed ^ crate::candidates::position_hash(&position));
        Self {
            position,
            visits: 0,
            virtual_visits: 0,
            children: Vec::new(),
            child_cells: Vec::new(),
            candidates: None,
            candidates_exhausted: false,
            evaluation: Some(evaluation),
            terminal_black_value: None,
            match_seed,
            sample_rng,
            proposal_draws: 0,
            coarse_budget: None,
            fine_grid: FineGridCache::Uninitialized,
            is_root: false,
            gumbel: None,
        }
    }

    pub(super) fn terminal(position: Position, black_value: f64, match_seed: u64) -> Self {
        debug_assert_eq!(position.phase(), Phase::Finished);
        let sample_rng =
            crate::candidates::splitmix64(match_seed ^ crate::candidates::position_hash(&position));
        Self {
            position,
            visits: 0,
            virtual_visits: 0,
            children: Vec::new(),
            child_cells: Vec::new(),
            candidates: None,
            candidates_exhausted: true,
            terminal_black_value: Some(black_value),
            evaluation: None,
            match_seed,
            sample_rng,
            proposal_draws: 0,
            coarse_budget: None,
            fine_grid: FineGridCache::Unavailable,
            is_root: false,
            gumbel: None,
        }
    }

    pub(super) fn new(
        position: Position,
        analysis: Option<&Analysis>,
        match_seed: u64,
        evaluator: &dyn Evaluator,
        stats: &mut SearchStats,
    ) -> Result<Self, EvaluationError> {
        let terminal_black_value = if position.phase() == Phase::Finished {
            Some(
                analysis
                    .map_or_else(|| Analysis::new(&position).outcome, |value| value.outcome)
                    .black_utility(),
            )
        } else {
            None
        };
        if let Some(black_value) = terminal_black_value {
            return Ok(Self::terminal(position, black_value, match_seed));
        }
        stats.evaluations += 1;
        let evaluation = evaluator.evaluate(&position)?;
        Ok(Self::from_evaluation(position, evaluation, match_seed))
    }

    /// Mark this node as the search root, so it takes exploration noise.
    ///
    /// Set by whoever builds the root rather than inferred, because a node has
    /// no view of the tree it will be placed in.
    pub(crate) fn mark_root(&mut self) {
        self.is_root = true;
    }

    /// Resolve a winning second pass before the first round, including for
    /// stepped callers that may stop immediately after the root evaluation.
    pub(crate) fn prepare_root(&mut self, config: SearchConfig, stats: &mut SearchStats) -> bool {
        self.mark_root();
        let Some(gumbel) = config.gumbel else {
            return false;
        };
        if self.position.consecutive_passes() == 0 {
            return false;
        }
        let pass = Action::Pass.apply(&self.position);
        if pass.position.phase() != Phase::Finished
            || pass.analysis.outcome.winner != Some(self.position.to_move())
        {
            return false;
        }

        // [E20] Keep the sampled alternatives for policy training. Resolve
        // them after refinement to omit refusals and aliases of the win.
        self.widen_gumbel(config, gumbel, stats, Some(&pass.position));
        let index = self
            .children
            .iter()
            .position(|c| c.candidate.action == Action::Pass)
            .expect("Gumbel always keeps pass");
        let value = pass.analysis.outcome.black_utility();
        let terminal = Self::terminal(pass.position, value, self.match_seed);
        super::back_up(self, &[index], value, Some(Box::new(terminal)), stats);
        stats.maximum_depth = 1;
        stats.terminal_leaves += 1;
        stats.simulations += 1;
        true
    }

    pub(crate) fn visits(&self) -> u32 {
        self.visits
    }

    pub(crate) fn matches_position(&self, position: &Position) -> bool {
        self.position == *position
    }

    /// Drop siblings and keep only the child for the committed move. Exact
    /// Position equality includes captures, pass count, rules, komi and mover.
    pub(crate) fn take_child(&mut self, action: Action, position: &Position) -> Option<Box<Node>> {
        self.children
            .iter_mut()
            .find(|child| child.candidate.action == action)
            .and_then(|child| child.node.take())
            .filter(|node| node.matches_position(position))
    }

    pub(crate) fn black_evaluation(&self) -> f64 {
        let current_value = self
            .evaluation
            .as_ref()
            .expect("nonterminal nodes are evaluated")
            .current_value;
        if self.position.to_move() == Color::Black {
            current_value
        } else {
            -current_value
        }
    }

    pub(super) fn widen(&mut self, config: SearchConfig, stats: &mut SearchStats) {
        if self.is_root
            && let Some(gumbel) = config.gumbel
        {
            if self.gumbel.is_none() {
                self.widen_gumbel(config, gumbel, stats, None);
            }
            return;
        }
        let progressive = (config.widening_coefficient
            * f64::from(self.visits + 1).powf(config.widening_exponent))
        .ceil() as usize;
        let desired = config
            .initial_candidates
            .max(progressive)
            .min(config.maximum_candidates);

        if config.coarse_pool > 0 {
            if self.coarse_budget.is_some_and(|budget| budget >= desired) {
                return;
            }
            let fresh = self.ensure_fine_grid(config);
            if matches!(self.fine_grid, FineGridCache::Ready(_)) {
                if fresh && self.is_root && config.root_top_candidates > 0 {
                    self.add_top_candidates(config.root_top_candidates, stats);
                }
                // Root only. The training target is the root visit
                // distribution, so that is where diversifying the proposal
                // changes what gets learned; noising deeper nodes would spend
                // simulations on worse moves without widening anything the
                // loop trains on.
                let noise = if self.is_root {
                    config.root_exploration_noise.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                self.widen_coarse_fine(desired, noise, stats);
                self.coarse_budget = Some(desired);
                normalize_priors(&mut self.children);
                return;
            }
            // Policy is not spatial (e.g. naive): fall through to the legacy path.
        }

        if self.candidates.is_none() {
            self.candidates = Some(CandidateSequence::new(&self.position, self.match_seed));
        }
        while self.children.len() < desired && !self.candidates_exhausted {
            if let Some(candidate) = self
                .candidates
                .as_mut()
                .expect("legacy candidate sequence initialized")
                .next_candidate()
            {
                let policy_logit = self
                    .evaluation
                    .as_ref()
                    .expect("playable nodes are evaluated")
                    .policy_logit(candidate.action);
                self.children.push(Child {
                    refused: false,
                    candidate,
                    policy_logit,
                    prior: 0.0,
                    beta: None,
                    proposal_count: 0,
                    visits: 0,
                    virtual_visits: 0,
                    black_value_sum: 0.0,
                    node: None,
                });
                stats.generated_candidates += 1;
            } else {
                self.candidates_exhausted = true;
            }
        }
        normalize_priors(&mut self.children);
    }

    /// Build the fine grid on first use, and say whether this call built it.
    fn ensure_fine_grid(&mut self, config: SearchConfig) -> bool {
        if !matches!(self.fine_grid, FineGridCache::Uninitialized) {
            return false;
        }
        self.fine_grid = self
            .evaluation
            .as_ref()
            .expect("playable nodes are evaluated")
            .fine_grid(&self.position, config.coarse_pool)
            .map_or(FineGridCache::Unavailable, FineGridCache::Ready);
        true
    }

    /// Add the `count` placements the policy rates highest as children, ahead
    /// of any sampled candidate. See [`SearchConfig::root_top_candidates`].
    fn add_top_candidates(&mut self, count: usize, stats: &mut SearchStats) {
        let FineGridCache::Ready(grid) = &self.fine_grid else {
            return;
        };
        let top = grid.top_cells(count, || 0.0);
        let evaluation = self
            .evaluation
            .as_ref()
            .expect("playable nodes are evaluated");
        for (point, _, _) in top {
            let action = Action::Place(point);
            self.children.push(Child::fresh(
                Candidate {
                    action,
                    source: CandidateSource::AreaSequence,
                },
                evaluation.policy_logit(action),
            ));
            stats.generated_candidates += 1;
        }
    }

    /// Draw the root's moves for Gumbel search, once: the top `m` of
    /// `logit + g` over every legal placement and the pass, without
    /// replacement. See [`GumbelConfig`].
    ///
    /// The pass is always a child, as it is under PUCT, because it is the move
    /// that can never be refused. When it misses the top `m` it is kept with no
    /// score and is chosen only if every considered move is refused.
    fn widen_gumbel(
        &mut self,
        config: SearchConfig,
        gumbel: GumbelConfig,
        stats: &mut SearchStats,
        winning_pass: Option<&Position>,
    ) {
        debug_assert!(self.children.is_empty(), "a Gumbel root draws once");
        let scale = gumbel.noise_scale;
        let mut rng = crate::candidates::splitmix64(self.sample_rng ^ GUMBEL_STREAM);
        let mut noise = move || {
            if scale == 0.0 {
                return 0.0;
            }
            rng = crate::candidates::splitmix64(rng);
            // Gumbel(0, 1) by inversion; the floor keeps ln(0) out.
            let uniform = crate::candidates::unit_f64(rng).max(f64::MIN_POSITIVE);
            -scale * (-uniform.ln()).ln()
        };
        let wanted = gumbel.considered.max(1);
        if config.coarse_pool > 0 {
            self.ensure_fine_grid(config);
        }
        let evaluation = self
            .evaluation
            .as_ref()
            .expect("playable nodes are evaluated");
        // (candidate, logit + g), placements first so a tie keeps a placement.
        let mut pool = Vec::new();
        if let FineGridCache::Ready(grid) = &self.fine_grid {
            use crate::precision::{Refinement, routing::Routing};
            let width = match gumbel.refinement {
                Refinement::Routed(Routing::Gain(width)) => wanted.max(width),
                Refinement::Routed(_) => wanted.saturating_mul(2),
                _ => wanted,
            };
            for (point, _, score) in grid.top_cells(width, &mut noise) {
                let point = if matches!(
                    gumbel.refinement,
                    Refinement::Routed(_) | Refinement::Center
                ) {
                    point
                } else {
                    crate::precision::Patch::new(&self.position, grid.dims(), point)
                        .choose(gumbel.refinement)
                };
                pool.push((
                    Candidate {
                        action: Action::Place(point),
                        source: CandidateSource::AreaSequence,
                    },
                    score,
                ));
            }
        } else {
            // A policy with no spatial map: rank the legacy sequence instead,
            // as far as the node's candidate ceiling.
            let mut sequence = CandidateSequence::new(&self.position, self.match_seed);
            while pool.len() < config.maximum_candidates {
                let Some(candidate) = sequence.next_candidate() else {
                    break;
                };
                if !matches!(candidate.action, Action::Pass) {
                    let score = evaluation.policy_logit(candidate.action) + noise();
                    pool.push((candidate, score));
                }
            }
        }
        pool.push((
            Candidate {
                action: Action::Pass,
                source: CandidateSource::Pass,
            },
            evaluation.policy_logit(Action::Pass) + noise(),
        ));
        pool.sort_by(|left, right| right.1.total_cmp(&left.1));
        if let crate::precision::Refinement::Routed(mode) = gumbel.refinement
            && let FineGridCache::Ready(grid) = &self.fine_grid
        {
            crate::precision::routing::prune(
                &self.position,
                grid.dims(),
                evaluation,
                &mut pool,
                wanted,
                mode,
            );
        }
        let considered = pool.len().min(wanted);
        let mut scores = Vec::with_capacity(considered + 1);
        for (rank, (candidate, score)) in pool.into_iter().enumerate() {
            let is_pass = matches!(candidate.action, Action::Pass);
            if rank >= considered && !is_pass {
                continue;
            }
            let eligible = if let Some(terminal) = winning_pass {
                if !is_pass
                    && candidate
                        .action
                        .try_apply(&self.position)
                        .is_none_or(|result| result.position == *terminal)
                {
                    continue;
                }
                is_pass
            } else {
                rank < considered
            };
            let policy_logit = evaluation.policy_logit(candidate.action);
            self.children.push(Child::fresh(candidate, policy_logit));
            scores.push(eligible.then_some(score));
            if !is_pass {
                stats.generated_candidates += 1;
            }
        }
        normalize_priors(&mut self.children);
        self.gumbel = Some(Box::new(GumbelRoot {
            scores,
            claimed_pass: winning_pass.is_some(),
            schedule: if winning_pass.is_some() {
                Vec::new()
            } else {
                considered_visit_schedule(considered, config.simulations)
            },
        }));
    }

    /// `sigma(completed q)` for every child, from the mover's side: `mctx`'s
    /// `qtransform_completed_by_mix_value`.
    ///
    /// A visited child's value is its mean. An unvisited one takes the mixed
    /// value: the node's own evaluation blended with the prior-weighted mean of
    /// its visited children, so a move nobody has tried is assumed about as
    /// good as the ones that were. Refused children get a value but are never
    /// asked for it.
    fn gumbel_sigma(&self, gumbel: GumbelConfig) -> Vec<f64> {
        let perspective = if self.position.to_move() == Color::Black {
            1.0
        } else {
            -1.0
        };
        let own = self
            .evaluation
            .as_ref()
            .expect("playable nodes are evaluated")
            .current_value;
        let live = || self.children.iter().filter(|child| !child.refused);
        let mut visits = 0.0;
        let mut visited_prior = 0.0;
        let mut weighted = 0.0;
        let mut most = 0_u32;
        for child in live() {
            most = most.max(child.visits);
            if child.visits > 0 {
                visits += f64::from(child.visits);
                let prior = child.prior.max(f64::MIN_POSITIVE);
                visited_prior += prior;
                weighted += prior * perspective * child.black_value();
            }
        }
        let mixed = if visited_prior > 0.0 {
            (own + visits * weighted / visited_prior) / (visits + 1.0)
        } else {
            own
        };
        let completed = self
            .children
            .iter()
            .map(|child| {
                if child.visits > 0 {
                    perspective * child.black_value()
                } else {
                    mixed
                }
            })
            .collect::<Vec<_>>();
        let (low, high) = if gumbel.rescale_values {
            self.children
                .iter()
                .zip(&completed)
                .filter(|(child, _)| !child.refused)
                .fold(
                    (f64::INFINITY, f64::NEG_INFINITY),
                    |(low, high), (_, &q)| (low.min(q), high.max(q)),
                )
        } else {
            (-1.0, 1.0)
        };
        let span = (high - low).max(1e-8);
        let weight = (gumbel.visit_offset + f64::from(most)) * gumbel.value_scale;
        completed
            .into_iter()
            .map(|q| weight * (q - low) / span)
            .collect()
    }

    /// Conditional softmax of the original policy logits plus completed Q.
    /// A winning pass instead gets the entire target from its single visit.
    pub(super) fn completed_q_policy(&self, gumbel: GumbelConfig) -> Option<Vec<f64>> {
        if self.gumbel.as_ref()?.claimed_pass {
            return Some(self.children.iter().map(|c| f64::from(c.visits)).collect());
        }
        let sigma = self.gumbel_sigma(gumbel);
        let mut policy: Vec<_> = self
            .children
            .iter()
            .zip(sigma)
            .filter(|(child, _)| !child.refused)
            .map(|(child, bonus)| child.policy_logit + bonus)
            .collect();
        let maximum = policy.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for logit in &mut policy {
            *logit = (*logit - maximum).exp();
        }
        let total: f64 = policy.iter().sum();
        for probability in &mut policy {
            *probability /= total;
        }
        Some(policy)
    }

    /// The root child the next simulation should take under Sequential
    /// Halving, or `None` when this is not a Gumbel root or nothing it
    /// considers is still playable.
    ///
    /// The simulation goes to the best `g + logit + sigma(q)` among considered
    /// moves started exactly as often as the schedule asks. In-flight descents
    /// count as started, so a leaf batch fills different slots. If no move
    /// matches -- a refusal removed it, or the search ran past its plan -- the
    /// least-started moves compete instead.
    pub(super) fn select_gumbel(&self, gumbel: GumbelConfig) -> Option<usize> {
        let root = self.gumbel.as_ref()?;
        let live = |index: &usize| root.scores[*index].is_some() && !self.children[*index].refused;
        let fewest = (0..self.children.len())
            .filter(live)
            .map(|index| self.children[index].started())
            .min()?;
        let wanted = root
            .schedule
            .get((self.visits + self.virtual_visits) as usize)
            .copied()
            .filter(|&target| {
                (0..self.children.len())
                    .filter(live)
                    .any(|index| self.children[index].started() == target)
            })
            .unwrap_or(fewest);
        let sigma = self.gumbel_sigma(gumbel);
        (0..self.children.len())
            .filter(live)
            .filter(|&index| self.children[index].started() == wanted)
            .map(|index| (index, root.scores[index].unwrap_or(0.0) + sigma[index]))
            .max_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| right.0.cmp(&left.0))
            })
            .map(|(index, _)| index)
    }

    /// The root's children in the order a Gumbel search would play them:
    /// considered moves by visits, then by `g + logit + sigma(q)`, then the
    /// rest by visits. Refused children are left out. `None` when this is not a
    /// Gumbel root or no considered move survived.
    pub(super) fn gumbel_order(&self, gumbel: GumbelConfig) -> Option<Vec<usize>> {
        let root = self.gumbel.as_ref()?;
        let sigma = self.gumbel_sigma(gumbel);
        let (mut considered, mut rest): (Vec<usize>, Vec<usize>) = (0..self.children.len())
            .filter(|&index| !self.children[index].refused)
            .partition(|&index| root.scores[index].is_some());
        if considered.is_empty() {
            return None;
        }
        let score = |index: usize| root.scores[index].unwrap_or(0.0) + sigma[index];
        considered.sort_by(|&left, &right| {
            self.children[right]
                .visits
                .cmp(&self.children[left].visits)
                .then_with(|| score(right).total_cmp(&score(left)))
                .then_with(|| left.cmp(&right))
        });
        rest.sort_by(|&left, &right| {
            self.children[right]
                .visits
                .cmp(&self.children[left].visits)
                .then_with(|| left.cmp(&right))
        });
        considered.extend(rest);
        Some(considered)
    }

    /// Extend the visit-count progressive-widening budget with IID coarse-to-fine
    /// draws from the net's policy map. Repeated cells increment proposal
    /// multiplicity on the existing child rather than triggering a retry. Each
    /// child's exact sampling probability beta is recorded, and pass is always
    /// available.
    /// `noise` is uniform mass mixed into the proposal; see
    /// [`SearchConfig::root_exploration_noise`]. Passed in rather than read
    /// from the config here because only the root takes it.
    pub(super) fn widen_coarse_fine(
        &mut self,
        desired: usize,
        noise: f64,
        stats: &mut SearchStats,
    ) {
        let FineGridCache::Ready(grid) = &self.fine_grid else {
            unreachable!("coarse-to-fine widening requires a cached grid");
        };
        // Ensure Pass is a candidate exactly once (it is not part of the grid).
        if !self
            .children
            .iter()
            .any(|child| matches!(child.candidate.action, Action::Pass))
        {
            let policy_logit = self
                .evaluation
                .as_ref()
                .expect("playable nodes are evaluated")
                .policy_logit(Action::Pass);
            self.children.push(Child {
                refused: false,
                candidate: Candidate {
                    action: Action::Pass,
                    source: CandidateSource::Pass,
                },
                policy_logit,
                prior: 0.0,
                beta: None,
                proposal_count: 0,
                visits: 0,
                virtual_visits: 0,
                black_value_sum: 0.0,
                node: None,
            });
        }

        let draw_count = desired.saturating_sub(self.proposal_draws);
        if draw_count == 0 {
            return;
        }
        let mut rng = self.sample_rng;
        let mut next = || {
            rng = crate::candidates::splitmix64(rng);
            crate::candidates::unit_f64(rng)
        };
        let samples =
            crate::coarse_fine::sample_candidates_noisy(grid, draw_count, noise, &mut next);
        self.sample_rng = rng;
        let known = self.child_cells.len();
        self.child_cells
            .extend(
                self.children[known..]
                    .iter()
                    .map(|child| match child.candidate.action {
                        Action::Place(point) => grid.cell_index(point),
                        Action::Pass => NO_CELL,
                    }),
            );
        for sample in samples {
            self.proposal_draws += 1;
            let action = Action::Place(sample.point);
            let cell = grid.cell_index(sample.point);
            if let Some(index) = self.child_cells.iter().position(|&known| known == cell) {
                self.children[index].proposal_count += 1;
                continue;
            }
            self.child_cells.push(cell);
            let policy_logit = self
                .evaluation
                .as_ref()
                .expect("playable nodes are evaluated")
                .policy_logit(action);
            self.children.push(Child {
                refused: false,
                candidate: Candidate {
                    action,
                    source: CandidateSource::AreaSequence,
                },
                policy_logit,
                prior: 0.0,
                beta: Some(sample.beta),
                proposal_count: 1,
                visits: 0,
                virtual_visits: 0,
                black_value_sum: 0.0,
                node: None,
            });
            stats.generated_candidates += 1;
        }
    }

    pub(super) fn select_child(&self, config: SearchConfig) -> usize {
        let parent_visits = f64::from((self.visits + self.virtual_visits).max(1)).sqrt();
        let perspective = if self.position.to_move() == Color::Black {
            1.0
        } else {
            -1.0
        };
        let first_play = config.first_play_reduction.map_or(0.0, |reduction| {
            let visited = self
                .children
                .iter()
                .filter(|child| !child.refused && child.started() > 0)
                .map(|child| child.prior)
                .sum::<f64>();
            let own = self
                .evaluation
                .as_ref()
                .expect("playable nodes are evaluated")
                .current_value;
            own - reduction * visited.sqrt()
        });
        self.children
            .iter()
            .enumerate()
            .filter(|(_, child)| !child.refused)
            .map(|(index, child)| {
                // Virtual loss counts an in-flight descent as a visit that scored
                // the worst possible value for the player to move. That both
                // shrinks the exploration bonus and drags the mean down, so a
                // second concurrent descent prefers a different branch instead of
                // piling onto the same one. It is removed when the real value
                // arrives, so it biases only the order of exploration, never the
                // statistics that survive the search.
                let pending = f64::from(child.virtual_visits);
                let total = f64::from(child.visits) + pending;
                let exploitation = if total == 0.0 {
                    first_play
                } else {
                    // Pending descents contribute -1 from the mover's perspective.
                    (perspective * child.black_value_sum - pending) / total
                };
                let exploration = config.exploration * child.prior * parent_visits / (1.0 + total);
                (index, exploitation + exploration)
            })
            .max_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| right.0.cmp(&left.0))
            })
            .map(|(index, _)| index)
            .expect("every playable node has pass as a candidate")
    }
}

/// Select a child the rules will actually allow.
///
/// Under [`Ruleset::Official`](vgo_core::Ruleset::Official) a placement that
/// takes only the mover's own stones is illegal, and nothing short of resolving
/// the move can tell -- so candidate generation cannot filter these out and the
/// check has to happen here, when a child is first chosen.
///
/// It costs nothing. The search was going to resolve that move anyway to build
/// the child position, and that already happens before the network sees
/// anything, so a refused candidate never reaches inference. A child that is
/// already expanded skips the check, because the rules accepted it when it was
/// expanded. Under `Vgo` `try_apply` never refuses, so this is one branch.
///
/// A refused child is **marked, not removed** -- see [`Child::refused`]. It is
/// then never selected again, and never appears in the assembled result.
///
/// Terminates because the pass candidate is always present and `pass` cannot
/// self-capture, so at worst every placement is marked and the pass is chosen.
pub(super) fn select_playable_child(
    node: &mut Node,
    config: SearchConfig,
) -> Option<(usize, Option<vgo_core::MoveResult>)> {
    while node.children.iter().any(|child| !child.refused) {
        let index = config
            .gumbel
            .and_then(|gumbel| node.select_gumbel(gumbel))
            .unwrap_or_else(|| node.select_child(config));
        // Already expanded, so the rules accepted it when it was expanded.
        if node.children[index].node.is_some() {
            return Some((index, None));
        }
        let child = &mut node.children[index];
        // [E19] The sampled cell sets the prior. Only a selected reply needs
        // a point. A second descent in this batch must reuse the first snap.
        if !node.is_root
            && config.gumbel.is_some_and(|g| g.rank_replies)
            && child.started() == 0
            && let FineGridCache::Ready(grid) = &node.fine_grid
            && let Action::Place(original) = child.candidate.action
        {
            let point = crate::precision::Patch::new(&node.position, grid.dims(), original)
                .choose(crate::precision::Refinement::Ranked);
            debug_assert_eq!(grid.cell_index(original), grid.cell_index(point));
            child.candidate.action = Action::Place(point);
        }
        if let Some(transition) = child.candidate.action.try_apply(&node.position) {
            return Some((index, Some(transition)));
        }
        child.refused = true;
    }
    None
}

pub(super) fn normalize_priors(children: &mut [Child]) {
    let maximum = children
        .iter()
        .map(|child| child.policy_logit)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for child in children.iter_mut() {
        child.prior = (child.policy_logit - maximum).exp();
        total += child.prior;
    }
    for child in children {
        child.prior /= total;
    }
}
