use std::fmt;

use vgo_core::Color;

use super::ordering::preferred_child_indices;
use crate::{Action, CandidateSource};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchConfig {
    pub simulations: u32,
    pub initial_candidates: usize,
    pub maximum_candidates: usize,
    pub widening_coefficient: f64,
    pub widening_exponent: f64,
    pub exploration: f64,
    /// Uniform mass mixed into the root's candidate proposal, in [0, 1).
    ///
    /// Candidates are *sampled* from the policy rather than enumerated, so a
    /// placement the network rates near zero is never proposed and never
    /// searched -- and the training target is the root visit distribution, so
    /// the next policy learns the same blind spot. That is a fixed point a
    /// self-play loop can sit in indefinitely.
    ///
    /// Mixing uniform mass into the proposal puts a floor under the rate at
    /// which underrated moves get looked at, which is what Dirichlet noise does
    /// for AlphaZero. It is applied at the root only, for the same reason
    /// AlphaZero does: that is where the target comes from, and noising deeper
    /// nodes would weaken the search without diversifying anything learned.
    ///
    /// `beta` is recomputed from the mixture, so the importance correction the
    /// policy target relies on stays exact.
    ///
    /// Zero disables it, which is the default: this changes what gets explored
    /// and so belongs to a run's identity rather than arriving silently.
    pub root_exploration_noise: f64,
    pub maximum_depth: u32,
    /// Coarse pool factor for coarse->fine candidate sampling. When > 0 and the
    /// policy exposes a fine grid, candidates are drawn from the net's own map
    /// instead of the legacy quasi-random sequence. 0 keeps the legacy behaviour.
    pub coarse_pool: usize,
    /// Softmax temperature applied to root visit counts when choosing the played
    /// move: the move is drawn with probability proportional to
    /// `visits^(1 / temperature)`. Zero is deterministic argmax, which is what
    /// arenas and any promotion-grade measurement want. Self-play generation
    /// wants a positive value for the opening plies so the same board does not
    /// always produce the same game. See `temperature_plies`.
    pub temperature: f64,
    /// Number of opening plies over which `temperature` applies. From this ply
    /// onward selection is deterministic argmax regardless of `temperature`.
    /// Sampling late endgame moves throws away won positions for no diversity
    /// benefit, because by then the visit distribution is what we want to trust.
    pub temperature_plies: u32,
    /// Number of leaves to collect and evaluate together per simulation round.
    /// One keeps the sequential path: descend, evaluate, back up. Larger values
    /// let a single game keep that many evaluations in flight, which is what
    /// fills inference batches when few games run concurrently. Virtual loss
    /// steers the concurrent descents apart. Values above one change which nodes
    /// get explored, so arenas comparing two models should use the same setting.
    pub leaf_batch: usize,
    /// First-play value for a child no simulation has reached yet.
    ///
    /// `None` keeps the original rule: an untried child is worth 0, an even
    /// game. That is optimistic for a side that is behind -- every untried move
    /// outranks every tried one, so a small search spreads one visit over each
    /// candidate and the move is decided by single noisy evaluations -- and
    /// pessimistic for a side that is ahead, which then never leaves its first
    /// child.
    ///
    /// `Some(r)` scores an untried child at the parent's own evaluation, from
    /// the mover's side, less `r * sqrt(prior mass already visited)`: the
    /// Leela Zero rule, which KataGo uses with r around 0.2.
    pub first_play_reduction: Option<f64>,
    /// Placements the root always considers: the `k` cells the policy rates
    /// highest, added before any sampled candidate. Zero adds none.
    ///
    /// Candidates are otherwise drawn from the policy with replacement, four at
    /// the first simulation, so a small search can miss the policy's own
    /// favourite. For play only: these children carry no sampling probability,
    /// so a training target built from them would have no importance weight.
    pub root_top_candidates: usize,
    /// Break ties in root visit counts by prior rather than by value.
    ///
    /// A small search leaves many children on one or two visits, and then the
    /// value tie-break picks whichever single evaluation was luckiest.
    pub prior_tie_break: bool,
    /// Gumbel root selection, replacing PUCT and progressive widening at the
    /// root only. `None` keeps PUCT. See [`GumbelConfig`].
    pub gumbel: Option<GumbelConfig>,
}

/// Gumbel root search, after Danihelka et al., "Policy improvement by planning
/// with Gumbel" (ICLR 2022), following `mctx`'s `gumbel_muzero_policy`.
///
/// The root samples `considered` moves without replacement by Gumbel-top-k
/// over the whole policy, spends the budget on them by Sequential Halving, and
/// plays the most-visited survivor with the best `g + logit + sigma(q)`. That
/// final score is what makes small budgets safe: with one simulation it is the
/// policy's choice, and value can only move it where value disagrees by enough
/// to outweigh the prior.
///
/// Sequential Halving plans its phases for `SearchConfig::simulations`, so a
/// search stopped early by a clock sees only the first phases. Nodes below the
/// root keep PUCT. For training, use the completed-Q target from the search
/// result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GumbelConfig {
    /// Enable a bounded number of exact same-cell comparisons.
    pub siblings: Option<crate::precision::siblings::Weights>,
    /// Within-cell placement selection, only on dense roots.
    pub refinement: crate::precision::Refinement,
    /// Rank snaps within sampled cells below the root on first selection.
    pub rank_replies: bool,
    /// Moves the root samples without replacement (m). The paper's 16.
    pub considered: usize,
    /// Scale on the Gumbel noise. 1 samples, as in training; 0 is the top `m`
    /// by logit and a deterministic choice, which `mctx` suggests for
    /// evaluation in perfect-information games.
    pub noise_scale: f64,
    /// `c_visit` in `sigma(q) = (c_visit + max visits) * c_scale * q`.
    pub visit_offset: f64,
    /// `c_scale` in the same transform.
    pub value_scale: f64,
    /// Min-max rescale the completed values over the root's children before
    /// the transform, as `mctx` does by default. Off maps value `v` in [-1, 1]
    /// to `(v + 1) / 2`.
    pub rescale_values: bool,
    /// Considered slots given to exact legal vertices instead of the
    /// lowest-ranked cells. See [`crate::precision::vertices`].
    pub vertices: usize,
    /// Which exact points compete for those slots.
    pub vertex_source: crate::precision::vertices::VertexSource,
    /// The logit that ranks a vertex and becomes its prior.
    pub vertex_rank: crate::precision::vertices::VertexRank,
}

impl GumbelConfig {
    /// `mctx`'s defaults: 16 moves, `c_visit` 50, `c_scale` 0.1, rescaled
    /// values, and deterministic noise for play.
    #[must_use]
    pub const fn play() -> Self {
        Self {
            siblings: None,
            refinement: crate::precision::Refinement::Center,
            rank_replies: false,
            considered: 16,
            noise_scale: 0.0,
            visit_offset: 50.0,
            value_scale: 0.1,
            rescale_values: true,
            vertices: 0,
            vertex_source: crate::precision::vertices::VertexSource::All,
            vertex_rank: crate::precision::vertices::VertexRank::Near,
        }
    }
}

impl SearchConfig {
    /// Apply the low-budget search options from a comma-separated list, the
    /// form the arena's `--search-options` takes. Empty changes nothing.
    ///
    /// - `fpu=R` sets [`Self::first_play_reduction`]
    /// - `top=K` sets [`Self::root_top_candidates`]
    /// - `prior-ties` sets [`Self::prior_tie_break`]
    /// - `gumbel=M` turns on a Gumbel root over `M` moves, from
    ///   [`GumbelConfig::play`]; `gumbel-noise=S`, `gumbel-visit-offset=C`,
    ///   `gumbel-value-scale=C` and `gumbel-raw-values` adjust it
    ///
    /// - `gumbel-refine=snap|ranked|zoom` changes only the continuous
    ///   placement in selected cells. The gain, mean and upside modes also
    ///   prune a wider shortlist. Use gainN to inspect N placements.
    ///   All modes need a positive coarse pool.
    /// - `rank-replies` uses ranked snapping for dense interior moves.
    ///   Independent of the root refinement, requires a Gumbel root.
    ///
    /// - `gumbel-vertices=K` gives K of the M considered slots to exact legal
    ///   vertices, ranked by `gumbel-vertex-rank=near|own`, from
    ///   `gumbel-vertex-source=all|cuts|sharp|cutsets|cutsets-contact`. Needs a positive
    ///   coarse pool and K <= M.
    ///
    /// # Errors
    /// An unknown option, a malformed or out-of-range number, or a `gumbel-`
    /// adjustment without `gumbel=M`.
    pub fn apply_options(&mut self, options: &str) -> Result<(), String> {
        fn number(key: &str, value: Option<&str>) -> Result<f64, String> {
            let text = value.ok_or_else(|| format!("{key} needs a value"))?;
            let parsed = text
                .parse::<f64>()
                .map_err(|_| format!("{key}={text} is not a number"))?;
            if parsed.is_finite() && parsed >= 0.0 {
                Ok(parsed)
            } else {
                Err(format!("{key}={text} must be finite and not negative"))
            }
        }
        fn adjust<'a>(
            gumbel: &'a mut Option<GumbelConfig>,
            key: &str,
        ) -> Result<&'a mut GumbelConfig, String> {
            gumbel
                .as_mut()
                .ok_or_else(|| format!("{key} needs gumbel=M"))
        }
        fn count(key: &str, value: Option<&str>) -> Result<usize, String> {
            let text = value.ok_or_else(|| format!("{key} needs a value"))?;
            text.parse::<usize>()
                .map_err(|_| format!("{key}={text} is not a count"))
        }
        let items = options
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(|item| match item.split_once('=') {
                Some((key, value)) => (key.trim(), Some(value.trim())),
                None => (item, None),
            })
            .collect::<Vec<_>>();
        let mut gumbel = None;
        for &(key, value) in &items {
            if key == "gumbel" {
                let considered = count(key, value)?;
                if considered == 0 {
                    return Err("gumbel=M needs at least one move".to_owned());
                }
                gumbel = Some(GumbelConfig {
                    considered,
                    ..GumbelConfig::play()
                });
            }
        }
        for &(key, value) in &items {
            match key {
                "gumbel" => {}
                "fpu" => self.first_play_reduction = Some(number(key, value)?),
                "top" => self.root_top_candidates = count(key, value)?,
                "prior-ties" if value.is_none() => self.prior_tie_break = true,
                "rank-replies" if value.is_none() => adjust(&mut gumbel, key)?.rank_replies = true,
                "gumbel-refine" => {
                    use crate::precision::{Refinement, routing::Routing};
                    let root = adjust(&mut gumbel, key)?;
                    root.refinement = match value {
                        Some("snap") => Refinement::Snap,
                        Some("ranked") => Refinement::Ranked,
                        Some("zoom") => Refinement::Zoom,
                        Some("gain") => {
                            Refinement::Routed(Routing::Gain(root.considered.saturating_mul(2)))
                        }
                        Some(s) if s.starts_with("gain") => {
                            let width = count(key, s.strip_prefix("gain"))?;
                            if width < root.considered {
                                return Err("gain shortlist must cover the search width".into());
                            }
                            Refinement::Routed(Routing::Gain(width))
                        }
                        Some("mean") => Refinement::Routed(Routing::Mean),
                        Some("upside") => Refinement::Routed(Routing::Upside),
                        _ => {
                            return Err(
                                "gumbel-refine needs snap, ranked, zoom, gain, mean or upside"
                                    .into(),
                            );
                        }
                    };
                }
                "gumbel-vertices" => adjust(&mut gumbel, key)?.vertices = count(key, value)?,
                "gumbel-vertex-source" => {
                    use crate::precision::vertices::VertexSource;
                    adjust(&mut gumbel, key)?.vertex_source = match value {
                        Some("all") => VertexSource::All,
                        Some("cuts") => VertexSource::Cuts,
                        Some("sharp") => VertexSource::Sharp,
                        Some("cutsets") => VertexSource::CutSets,
                        Some("cutsets-contact") => VertexSource::CutSetsContact,
                        _ => {
                            return Err(
                                "gumbel-vertex-source needs all, cuts, sharp, cutsets or cutsets-contact"
                                    .into()
                            );
                        }
                    };
                }
                "gumbel-vertex-rank" => {
                    use crate::precision::vertices::VertexRank;
                    adjust(&mut gumbel, key)?.vertex_rank = match value {
                        Some("near") => VertexRank::Near,
                        Some("own") => VertexRank::Own,
                        _ => return Err("gumbel-vertex-rank needs near or own".into()),
                    };
                }
                "gumbel-noise" => adjust(&mut gumbel, key)?.noise_scale = number(key, value)?,
                "gumbel-visit-offset" => {
                    adjust(&mut gumbel, key)?.visit_offset = number(key, value)?;
                }
                "gumbel-value-scale" => {
                    adjust(&mut gumbel, key)?.value_scale = number(key, value)?;
                }
                "gumbel-raw-values" if value.is_none() => {
                    adjust(&mut gumbel, key)?.rescale_values = false;
                }
                _ => return Err(format!("unknown search option {key}")),
            }
        }
        if let Some(g) = gumbel
            && g.vertices > g.considered.max(1)
        {
            return Err("gumbel-vertices cannot exceed the considered moves".into());
        }
        if gumbel.is_some() {
            self.gumbel = gumbel;
        }
        Ok(())
    }

    #[must_use]
    pub const fn canary(simulations: u32) -> Self {
        Self {
            simulations,
            initial_candidates: 4,
            maximum_candidates: 96,
            widening_coefficient: 2.0,
            widening_exponent: 0.5,
            exploration: 1.5,
            root_exploration_noise: 0.0,
            maximum_depth: 64,
            coarse_pool: 0,
            temperature: 0.0,
            temperature_plies: 0,
            leaf_batch: 1,
            first_play_reduction: None,
            root_top_candidates: 0,
            prior_tie_break: false,
            gumbel: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SearchStats {
    pub simulations: u32,
    pub evaluations: u64,
    pub expanded_nodes: u64,
    pub generated_candidates: u64,
    pub terminal_leaves: u64,
    pub depth_limited_leaves: u64,
    pub maximum_depth: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChildSummary {
    pub action: Action,
    pub source: CandidateSource,
    pub prior: f64,
    pub visits: u32,
    pub black_value: f64,
    /// Number of IID coarse-to-fine proposal draws that selected this placement.
    /// Legacy candidates and the deterministically enumerated pass action use 0.
    pub proposal_count: u32,
    /// Coarse->fine sampling probability beta = P_coarse * P_fine for this
    /// candidate, or None for legacy (quasi-random) candidates and pass. Used by
    /// training for the Sampled-AlphaZero importance correction on the target.
    pub beta: Option<f64>,
}

#[derive(Clone)]
pub struct SearchResult {
    pub action: Action,
    pub children: Vec<ChildSummary>,
    /// Gumbel's noise-free improved policy conditional on the returned children.
    pub completed_q_policy: Option<Vec<f64>>,
    pub stats: SearchStats,
    /// Child indices in the order the caller should try them. Under deterministic
    /// selection this is visit-count order; under a positive temperature the head
    /// of the list is drawn from `visits^(1 / temperature)` instead. Held as an
    /// order rather than a single choice so a caller that cannot play the first
    /// action falls back through the same ranking the selection policy produced.
    pub(super) order: Vec<usize>,
}

impl fmt::Debug for SearchResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = f.debug_struct("SearchResult");
        result
            .field("action", &self.action)
            .field("children", &self.children)
            .field("stats", &self.stats)
            .field("order", &self.order);
        // vgo-verify hashes this output. Preserve its PUCT digest when there
        // is no completed-Q policy to report.
        if let Some(policy) = &self.completed_q_policy {
            result.field("completed_q_policy", policy);
        }
        result.finish()
    }
}

impl SearchResult {
    /// Build a result whose selection order is deterministic visit order. For
    /// callers (mainly tests) that assemble a result directly rather than by
    /// searching; `search_at_ply` sets the order from the selection policy.
    #[must_use]
    pub fn from_children(
        action: Action,
        children: Vec<ChildSummary>,
        stats: SearchStats,
        to_move: Color,
    ) -> Self {
        let order = preferred_child_indices(&children, to_move, false);
        Self {
            action,
            children,
            completed_q_policy: None,
            stats,
            order,
        }
    }

    /// Root evaluation from Black's perspective: the visit-weighted mean of the
    /// children's values.
    ///
    /// Each child's `black_value` is the mean outcome backed up through it, so
    /// weighting by visits reconstructs what the root's own accumulator holds.
    /// Callers use this to judge whether a game is decided; it is deliberately
    /// not the raw network head, which has not been corrected by search.
    #[must_use]
    pub fn root_black_value(&self) -> f64 {
        let visits: u32 = self.children.iter().map(|child| child.visits).sum();
        if visits == 0 {
            return 0.0;
        }
        self.children
            .iter()
            .map(|child| child.black_value * f64::from(child.visits))
            .sum::<f64>()
            / f64::from(visits)
    }

    /// Actions in selection order. `to_move` is retained for API compatibility;
    /// the order is already resolved from the searching player's perspective.
    #[must_use]
    pub fn actions_by_preference(&self, _to_move: Color) -> Vec<Action> {
        self.order
            .iter()
            .map(|&index| self.children[index].action)
            .collect()
    }
}
