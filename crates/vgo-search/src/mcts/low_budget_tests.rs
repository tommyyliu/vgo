//! First-play reduction, root top candidates, prior tie-breaks and the Gumbel
//! root: the options for searches of a few simulations.

use vgo_core::{Color, Point, Position, Stone};

use crate::{Action, Evaluation, EvaluationError, Evaluator, FineGrid, Policy};

use super::node::considered_visit_schedule;
use super::{
    ChildSummary, GumbelConfig, Node, SearchConfig, SearchStats, preferred_child_indices,
    search_at_ply, search_with_evaluator,
};

const SIDE: usize = 8;

/// An 8x8 policy flat apart from one raised cell, with the pass far below.
/// `logit` reads the same grid, as the model's `DensePolicy` does.
struct PeakPolicy {
    peak: (usize, usize),
    height: f32,
}

impl PeakPolicy {
    fn cell_logit(&self, row: usize, col: usize) -> f32 {
        if (row, col) == self.peak {
            self.height
        } else {
            0.0
        }
    }
}

impl Policy for PeakPolicy {
    fn logit(&self, action: Action) -> f64 {
        match action {
            Action::Pass => -8.0,
            Action::Place(point) => {
                let col = ((point.x * SIDE as f64).floor() as usize).min(SIDE - 1);
                let row = ((point.y * SIDE as f64).floor() as usize).min(SIDE - 1);
                f64::from(self.cell_logit(row, col))
            }
        }
    }

    fn fine_grid(&self, position: &Position, coarse: usize) -> Option<FineGrid> {
        Some(FineGrid::build(position, SIDE, SIDE, coarse, |row, col| {
            self.cell_logit(row, col)
        }))
    }
}

struct PeakEvaluator {
    peak: (usize, usize),
    height: f32,
}

impl Evaluator for PeakEvaluator {
    fn evaluate(&self, _position: &Position) -> Result<Evaluation, EvaluationError> {
        Ok(Evaluation::new(
            0.0,
            Box::new(PeakPolicy {
                peak: self.peak,
                height: self.height,
            }),
        ))
    }
}

/// A policy whose cells rank strictly by index, so every draw has one order.
struct RankedPolicy;

impl Policy for RankedPolicy {
    fn logit(&self, action: Action) -> f64 {
        match action {
            Action::Pass => -8.0,
            Action::Place(point) => {
                let col = ((point.x * SIDE as f64).floor() as usize).min(SIDE - 1);
                let row = ((point.y * SIDE as f64).floor() as usize).min(SIDE - 1);
                -0.01 * (row * SIDE + col) as f64
            }
        }
    }

    fn fine_grid(&self, position: &Position, coarse: usize) -> Option<FineGrid> {
        Some(FineGrid::build(position, SIDE, SIDE, coarse, |row, col| {
            -0.01 * (row * SIDE + col) as f32
        }))
    }
}

struct RankedEvaluator;

impl Evaluator for RankedEvaluator {
    fn evaluate(&self, _position: &Position) -> Result<Evaluation, EvaluationError> {
        Ok(Evaluation::new(0.0, Box::new(RankedPolicy)))
    }
}

/// Flat policy, no spatial map; the value says the last stone was well placed
/// when it is in the left half, for whichever side placed it.
struct LeftHalfWins;

impl Evaluator for LeftHalfWins {
    fn evaluate(&self, position: &Position) -> Result<Evaluation, EvaluationError> {
        struct Flat;
        impl Policy for Flat {
            fn logit(&self, _action: Action) -> f64 {
                0.0
            }
        }
        let placed_well = position.stones().last().is_some_and(|stone| stone.x < 0.5);
        let value = if placed_well { -0.9 } else { 0.9 };
        Ok(Evaluation::new(value, Box::new(Flat)))
    }
}

fn empty_board() -> Position {
    Position::new(1.0 / 18.0, Vec::new(), Color::Black)
}

fn cell_centre(row: usize, col: usize) -> Point {
    Point::new(
        (col as f64 + 0.5) / SIDE as f64,
        (row as f64 + 0.5) / SIDE as f64,
    )
}

fn grid_config(simulations: u32) -> SearchConfig {
    SearchConfig {
        coarse_pool: 2,
        ..SearchConfig::canary(simulations)
    }
}

#[test]
fn the_halving_schedule_matches_mctx() {
    assert_eq!(considered_visit_schedule(4, 8), [0, 0, 0, 0, 1, 1, 2, 2]);
    assert_eq!(
        considered_visit_schedule(4, 16),
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    );
    assert_eq!(considered_visit_schedule(16, 8), [0; 8]);
    assert_eq!(considered_visit_schedule(1, 3), [0, 1, 2]);
    assert_eq!(considered_visit_schedule(2, 5), [0, 0, 1, 1, 2]);
    assert_eq!(considered_visit_schedule(16, 200).len(), 200);
}

/// The guarantee that makes Gumbel safe at tiny budgets: with one simulation
/// and no noise it plays the policy's favourite. The plain search draws four
/// candidates with replacement and misses a mild favourite most of the time,
/// which the second half checks so this test can tell the two apart.
#[test]
fn one_gumbel_simulation_plays_the_policy_favourite() {
    let peak = (2, 5);
    let evaluator = PeakEvaluator { peak, height: 0.5 };
    let favourite = Action::Place(cell_centre(peak.0, peak.1));
    let mut plain_misses = 0;
    for seed in 1..=20 {
        let gumbel = SearchConfig {
            gumbel: Some(GumbelConfig::play()),
            ..grid_config(1)
        };
        let result = search_with_evaluator(&empty_board(), gumbel, seed, &evaluator).unwrap();
        assert_eq!(result.action, favourite, "seed {seed}");
        let plain =
            search_with_evaluator(&empty_board(), grid_config(1), seed, &evaluator).unwrap();
        plain_misses += usize::from(plain.action != favourite);
    }
    assert!(
        plain_misses >= 10,
        "plain search missed only {plain_misses} of 20"
    );
}

#[test]
fn a_top_candidate_puts_the_favourite_in_a_one_simulation_search() {
    let peak = (6, 1);
    let evaluator = PeakEvaluator { peak, height: 0.5 };
    let favourite = Action::Place(cell_centre(peak.0, peak.1));
    for seed in 1..=20 {
        let config = SearchConfig {
            root_top_candidates: 1,
            ..grid_config(1)
        };
        let result = search_with_evaluator(&empty_board(), config, seed, &evaluator).unwrap();
        assert_eq!(result.action, favourite, "seed {seed}");
    }
}

/// Sequential Halving's budget, end to end: four moves, sixteen simulations.
/// The two that survive the first phase finish on six visits, the others on
/// two. Equal values, so the survivors are the policy's top two.
#[test]
fn sequential_halving_spends_the_planned_visits() {
    for leaf_batch in [1, 4] {
        let config = SearchConfig {
            leaf_batch,
            gumbel: Some(GumbelConfig {
                considered: 4,
                ..GumbelConfig::play()
            }),
            ..grid_config(16)
        };
        let result = search_at_ply(&empty_board(), config, 3, &RankedEvaluator, 0).unwrap();
        let visits = |cell: usize| {
            let target = Action::Place(cell_centre(cell / SIDE, cell % SIDE));
            result
                .children
                .iter()
                .find(|child| child.action == target)
                .map_or(0, |child| child.visits)
        };
        let context = format!("leaf batch {leaf_batch}");
        assert_eq!(
            [visits(0), visits(1), visits(2), visits(3)],
            [6, 6, 2, 2],
            "{context}"
        );
        assert_eq!(
            result.children.len(),
            5,
            "four moves and the pass, {context}"
        );
        assert_eq!(result.action, Action::Place(cell_centre(0, 0)), "{context}");
    }
}

/// Value moves the choice when it disagrees by enough: a flat policy, and
/// only left-half moves win. Without a spatial map the root ranks the legacy
/// candidates. Without noise the root always finds the left half.
///
/// With noise it samples from the improved policy rather than taking its
/// best: a few visits put a value gap at a few logits, about the spread of
/// the top Gumbel draws among a hundred flat moves, so it finds the left half
/// usually rather than always.
#[test]
fn a_gumbel_root_plays_the_move_the_value_favours() {
    for noise_scale in [0.0, 1.0] {
        let mut left = 0;
        let mut searches = 0;
        for colour in [Color::Black, Color::White] {
            for seed in 1..=8 {
                let opponent = Stone::new(0.9, 0.9, colour.other());
                let position = Position::new(0.05, vec![opponent], colour);
                let config = SearchConfig {
                    gumbel: Some(GumbelConfig {
                        noise_scale,
                        ..GumbelConfig::play()
                    }),
                    ..SearchConfig::canary(64)
                };
                let result = search_with_evaluator(&position, config, seed, &LeftHalfWins).unwrap();
                let Action::Place(point) = result.action else {
                    panic!("{colour:?} passed, seed {seed}");
                };
                searches += 1;
                left += usize::from(point.x < 0.5);
            }
        }
        let needed = if noise_scale == 0.0 {
            searches
        } else {
            searches * 3 / 4
        };
        assert!(
            left >= needed,
            "noise {noise_scale}: left half in {left} of {searches}"
        );
    }
}

/// Behind, with the first-play value at an even game, an untried child
/// outranks a tried one that scored below even. With the reduction it is
/// scored from the parent's own value and the tried child keeps the visit.
/// Exploration is near zero so only first play decides.
#[test]
fn first_play_reduction_scores_untried_moves_from_the_parent() {
    struct Behind;
    impl Evaluator for Behind {
        fn evaluate(&self, _position: &Position) -> Result<Evaluation, EvaluationError> {
            Ok(Evaluation::new(-0.6, Box::new(RankedPolicy)))
        }
    }
    let position = empty_board();
    let mut root = Node::from_evaluation(position.clone(), Behind.evaluate(&position).unwrap(), 7);
    let base = SearchConfig {
        exploration: 0.01,
        ..grid_config(1)
    };
    root.widen(base, &mut SearchStats::default());
    assert!(root.children.len() >= 2);
    for child in root.children.iter_mut().skip(2) {
        child.refused = true;
    }
    root.visits = 1;
    root.children[0].visits = 1;
    // Black to move scored -0.5 there: below even, above the parent's -0.6.
    root.children[0].black_value_sum = -0.5;
    assert_eq!(root.select_child(base), 1, "first play at an even game");
    let reduced = SearchConfig {
        first_play_reduction: Some(0.2),
        ..base
    };
    assert_eq!(root.select_child(reduced), 0, "first play from the parent");
}

#[test]
fn prior_tie_break_prefers_the_policy_over_one_lucky_value() {
    let child = |x: f64, prior: f64, black_value: f64| ChildSummary {
        action: Action::Place(Point::new(x, 0.5)),
        source: crate::CandidateSource::AreaSequence,
        prior,
        visits: 1,
        black_value,
        proposal_count: 0,
        beta: None,
    };
    let children = [child(0.2, 0.7, 0.1), child(0.8, 0.1, 0.4)];
    assert_eq!(
        preferred_child_indices(&children, Color::Black, false),
        [1, 0]
    );
    assert_eq!(
        preferred_child_indices(&children, Color::Black, true),
        [0, 1]
    );
}

#[test]
fn search_options_parse_and_reject_mistakes() {
    let mut config = SearchConfig::canary(8);
    config
        .apply_options(
            "fpu=0.2, top=4,prior-ties,gumbel=8,gumbel-noise=1,gumbel-visit-offset=10,\
             gumbel-value-scale=0.3,gumbel-raw-values",
        )
        .unwrap();
    assert_eq!(config.first_play_reduction, Some(0.2));
    assert_eq!(config.root_top_candidates, 4);
    assert!(config.prior_tie_break);
    assert_eq!(
        config.gumbel,
        Some(GumbelConfig {
            considered: 8,
            noise_scale: 1.0,
            visit_offset: 10.0,
            value_scale: 0.3,
            rescale_values: false,
            ..GumbelConfig::play()
        })
    );
    let mut plain = SearchConfig::canary(8);
    plain.apply_options("").unwrap();
    assert_eq!(plain, SearchConfig::canary(8));
    for bad in [
        "gumbel-noise=1",
        "gumbel-refine=zoom",
        "rank-replies",
        "gumbel=8,rank-replies=false",
        "gumbel=8,gumbel-refine=unknown",
        "gumbel=8,gumbel-refine=gain7",
        "bogus",
        "fpu=-1",
        "fpu=x",
        "fpu",
        "gumbel=0",
        "prior-ties=1",
    ] {
        assert!(
            SearchConfig::canary(8).apply_options(bad).is_err(),
            "{bad} was accepted"
        );
    }
}

#[test]
fn ranked_replies_defer_snapping_until_selection() {
    use crate::precision::{Patch, Refinement};
    let p = Position::new(
        0.1,
        vec![
            Stone::new(0.41, 0.44, Color::White),
            Stone::new(0.68, 0.48, Color::Black),
        ],
        Color::Black,
    );
    let mut config = grid_config(256);
    config.apply_options("gumbel=8,rank-replies").unwrap();
    config.initial_candidates = 96;
    let make_node = || Node::from_evaluation(p.clone(), RankedEvaluator.evaluate(&p).unwrap(), 73);
    let mut node = make_node();
    node.widen(config, &mut SearchStats::default());
    let mut ordinary = make_node();
    ordinary.widen(
        SearchConfig {
            gumbel: None,
            ..config
        },
        &mut SearchStats::default(),
    );
    let mut changed = 0;
    for i in 0..node.children.len() {
        let action = ordinary.children[i].candidate.action;
        assert_eq!(node.children[i].candidate.action, action);
        let expected = match action {
            Action::Pass => Action::Pass,
            Action::Place(q) => {
                Action::Place(Patch::new(&p, (SIDE, SIDE), q).choose(Refinement::Ranked))
            }
        };
        changed += usize::from(action != expected);
        for (j, child) in node.children.iter_mut().enumerate() {
            child.refused = i != j;
        }
        for pending in 0..=1 {
            node.children[i].virtual_visits = pending;
            let (selected, transition) = super::select_playable_child(&mut node, config).unwrap();
            assert_eq!(selected, i);
            assert_eq!(node.children[i].candidate.action, expected);
            assert_eq!(transition.unwrap().position, expected.apply(&p).position);
            assert_eq!(node.children[i].prior, ordinary.children[i].prior);
        }
    }
    assert!(changed > 0);
}

/// Two moves, one visit each: the tie in visits goes to value, not to the
/// policy's slight preference or to child order. Cell 1 is ranked just below
/// cell 0 but wins on value.
#[test]
fn a_gumbel_root_breaks_equal_visits_by_value() {
    struct SecondColumnWins;
    impl Evaluator for SecondColumnWins {
        fn evaluate(&self, position: &Position) -> Result<Evaluation, EvaluationError> {
            let column = position
                .stones()
                .last()
                .map(|stone| ((stone.x * SIDE as f64).floor() as usize).min(SIDE - 1));
            // For the side to move, whose opponent placed the last stone.
            let value = if column == Some(1) { -0.5 } else { 0.5 };
            Ok(Evaluation::new(value, Box::new(RankedPolicy)))
        }
    }
    let config = SearchConfig {
        gumbel: Some(GumbelConfig {
            considered: 2,
            ..GumbelConfig::play()
        }),
        ..grid_config(2)
    };
    let result = search_with_evaluator(&empty_board(), config, 5, &SecondColumnWins).unwrap();
    assert_eq!(result.action, Action::Place(cell_centre(0, 1)));
    assert!(result.children.iter().all(|child| child.visits <= 1));
}

#[test]
fn refinement_preserves_ranked_cells_priors_and_pass() {
    let p = Position::new(
        0.1,
        vec![
            Stone::new(0.41, 0.44, Color::White),
            Stone::new(0.68, 0.48, Color::Black),
        ],
        Color::Black,
    );
    let run = |options: &str| {
        let mut config = grid_config(64);
        config.apply_options(options).unwrap();
        search_with_evaluator(&p, config, 73, &RankedEvaluator)
            .unwrap()
            .children
    };
    let plain = run("gumbel=32");
    assert!(plain.iter().any(|c| c.action == Action::Pass));
    let cell = |q: Point| ((q.x * SIDE as f64) as usize, (q.y * SIDE as f64) as usize);
    for mode in ["snap", "ranked", "zoom"] {
        let refined = run(&format!("gumbel=32,gumbel-refine={mode}"));
        assert_eq!(plain.len(), refined.len());
        let mut changed = false;
        for (a, b) in plain.iter().zip(&refined) {
            match (a.action, b.action) {
                (Action::Pass, Action::Pass) => (),
                (Action::Place(q), Action::Place(r)) => {
                    assert_eq!(cell(q), cell(r));
                    assert!(vgo_core::is_legal_placement(&p, r.x, r.y));
                    changed |= q != r;
                }
                _ => panic!("pass moved"),
            }
            assert_eq!(a.prior, b.prior);
        }
        assert!(changed, "{mode} never changed a placement");
    }
}

#[test]
fn gumbel_claims_a_winning_second_pass_even_outside_the_draw() {
    for (side, komi, black_value) in [(Color::Black, -0.01, 1.), (Color::White, 0.01, -1.)] {
        let pos = Position::new(1. / 18., vec![], side)
            .with_komi(komi)
            .with_passes(1);
        for batch in [1, 4] {
            let mut cfg = grid_config(64);
            cfg.leaf_batch = batch;
            // Pass is below every placement in the ranked policy.
            cfg.apply_options("gumbel=4").unwrap();
            let direct = search_at_ply(&pos, cfg, 1, &RankedEvaluator, 1).unwrap();
            assert_eq!(direct.action, Action::Pass);
            let mut stepped = crate::SteppedSearch::new(pos.clone(), cfg, 1, 1);
            assert_eq!(stepped.next_batch().len(), 1);
            stepped
                .submit(vec![RankedEvaluator.evaluate(&pos).unwrap()])
                .unwrap();
            assert!(stepped.finished());
            for r in [direct, stepped.finish().unwrap()] {
                assert_eq!(r.actions_by_preference(side)[0], Action::Pass);
                assert!(r.claimed_pass);
                assert_eq!(r.root_black_value(), black_value);
                assert_eq!(r.stats.simulations, 1);
                assert_eq!(r.stats.terminal_leaves, 1);
                assert_eq!(r.stats.evaluations, 1);
                assert_eq!(r.children.len(), 5);
                let target = r.completed_q_policy.unwrap();
                assert_eq!(target.len(), r.children.len());
                for (child, p) in r.children.iter().zip(target) {
                    let expected = u32::from(child.action == Action::Pass);
                    assert_eq!(child.visits, expected);
                    assert_eq!(p, f64::from(expected));
                }
            }
            for other in [
                pos.clone().with_komi(-komi),
                pos.clone().with_komi(0.),
                pos.clone().with_passes(0),
            ] {
                let normal = search_at_ply(&other, cfg, 1, &RankedEvaluator, 1).unwrap();
                assert!(!normal.claimed_pass);
                assert_eq!(normal.stats.simulations, 64);
                assert_ne!(normal.action, Action::Pass);
            }
        }
        let plain = search_at_ply(&pos, grid_config(64), 1, &RankedEvaluator, 1).unwrap();
        assert_eq!(plain.stats.simulations, 64);
    }
}

#[test]
fn winning_pass_excludes_no_op_placements_and_official_refusals() {
    let mut cfg = grid_config(24);
    cfg.apply_options("gumbel=4,gumbel-noise=1").unwrap();
    for rules in [vgo_core::Ruleset::Vgo, vgo_core::Ruleset::Official] {
        let pos = Position::new(0.4, vec![], Color::White)
            .with_ruleset(rules)
            .with_komi(0.01)
            .with_passes(1);
        let r = search_at_ply(&pos, cfg, 1, &RankedEvaluator, 1).unwrap();
        assert_eq!(r.action, Action::Pass);
        assert_eq!(r.children.len(), 1);
        assert_eq!(r.children[0].prior, 1.0);
        assert_eq!(r.completed_q_policy.unwrap(), vec![1.]);
    }
}
