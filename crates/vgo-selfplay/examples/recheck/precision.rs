//! Measure within-cell alternatives on existing replay positions.
use serde_json::{Value, json};
use vgo_core::{Color, Phase, Point, Position};
use vgo_search::{
    Action, Evaluator, GumbelConfig,
    precision::{Patch, local_features},
    search_with_evaluator,
};
use vgo_selfplay::generation::search_config;

pub(super) fn force(p: &Position, a: Action, n: u32, seed: u64, evaluator: &dyn Evaluator) -> f64 {
    let result = a.apply(p);
    let sign = if p.to_move() == Color::Black { 1. } else { -1. };
    sign * if result.position.phase() == Phase::Finished {
        result.analysis.outcome.black_utility()
    } else {
        search_with_evaluator(
            &result.position,
            search_config(n, 16, 0., 0, 4, 321, 0., 6.),
            seed,
            evaluator,
        )
        .unwrap()
        .root_black_value()
    }
}

fn proposals(
    p: &Position,
    row: &Value,
    evaluator: &dyn Evaluator,
    considered: usize,
) -> vgo_search::SearchResult {
    let seed = row["seed"].as_u64().unwrap();
    let mut config = search_config(1, 16, 0., 0, 1, 321, 0., 6.);
    config.gumbel = Some(GumbelConfig {
        considered,
        ..GumbelConfig::play()
    });
    search_with_evaluator(p, config, seed, evaluator).unwrap()
}

pub(super) fn labels(p: &Position, row: &Value, evaluator: &dyn Evaluator, budget: u32) -> Value {
    let seed = row["seed"].as_u64().unwrap();
    let root = proposals(p, row, evaluator, 32);
    let mut cells = vec![];
    for (i, c) in root.children.iter().enumerate() {
        let Action::Place(base) = c.action else {
            continue;
        };
        if i >= 8 {
            break;
        }
        let patch = Patch::new(p, (128, 128), base);
        let probes = patch.proposals();
        let mut actions: Vec<Point> = probes.iter().map(|a| a.point).collect();
        let ns = actions.len();
        for (_, q) in patch.quadrants(patch.center, 0) {
            if !actions.contains(&q) {
                actions.push(q);
            }
        }
        // Sample a finer proposal without choosing it by its verification score.
        for (j, (center, _)) in patch.quadrants(patch.center, 0).enumerate() {
            if let Some((_, q)) = patch
                .quadrants(center, 1)
                .nth((seed as usize).wrapping_add(j) % 4)
                && !actions.contains(&q)
            {
                actions.push(q);
            }
        }
        if actions.len() < 2 {
            continue;
        }
        let labels: Vec<_> = actions
            .iter()
            .map(|&q| {
                let value = force(
                    p,
                    Action::Place(q),
                    budget,
                    seed ^ 0x76543210fedcba98,
                    evaluator,
                );
                json!({"xy":[q.x,q.y], "x":local_features(p,q), "q":value})
            })
            .collect();
        cells.push(json!({"snap_count":ns,"moves":labels}));
    }
    json!({"game":row["game"],"ply":row["ply"],"budget":budget,"cells":cells})
}

fn xy(a: Action) -> Option<[f64; 2]> {
    if let Action::Place(q) = a {
        Some([q.x, q.y])
    } else {
        None
    }
}

pub(super) fn trial(
    p: &Position,
    row: &Value,
    evaluator: &dyn Evaluator,
    budget: u32,
    mode: &str,
) -> Value {
    use std::time::Instant;
    use vgo_search::precision::Refinement;
    let seed = row["seed"].as_u64().unwrap();
    let mut out = json!({"game":row["game"],"ply":row["ply"],"budget":budget});
    let mut checked = Vec::<(Action, [f64; 2])>::new();
    use vgo_search::precision::routing::Routing;
    for (name, refinement) in [
        ("center", Refinement::Center),
        ("snap", Refinement::Snap),
        ("ranked", Refinement::Ranked),
        ("zoom", Refinement::Zoom),
        ("gain", Refinement::Routed(Routing::Gain(64))),
        ("gain128", Refinement::Routed(Routing::Gain(128))),
        ("gain256", Refinement::Routed(Routing::Gain(256))),
        ("gain512", Refinement::Routed(Routing::Gain(512))),
        ("mean", Refinement::Routed(Routing::Mean)),
        ("upside", Refinement::Routed(Routing::Upside)),
    ] {
        let include = match mode {
            "all" => !matches!(refinement, Refinement::Routed(_)),
            "transfer" => matches!(name, "snap" | "ranked" | "gain" | "gain256"),
            "routes" => matches!(name, "snap" | "ranked" | "gain" | "mean" | "upside"),
            "widths" | "shortlists" => !matches!(name, "center" | "zoom"),
            _ => mode == name,
        };
        if !include {
            continue;
        }
        let mut config = search_config(
            budget,
            16,
            0.,
            0,
            4,
            321,
            0.,
            if mode == "transfer" { 4. } else { 6. },
        );
        config.gumbel = Some(GumbelConfig {
            considered: 32,
            refinement,
            ..GumbelConfig::play()
        });
        let start = Instant::now();
        let root = search_with_evaluator(p, config, seed, evaluator).unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        let a = root.action;
        let mut entry =
            json!({"action":xy(a),"seconds":elapsed,"evaluations":root.stats.evaluations});
        if matches!(mode, "all" | "transfer" | "widths" | "routes") {
            if !checked.iter().any(|x| x.0 == a) {
                let values = [0x9b05688c2b3e6c1f_u64, 0x5be0cd19137e2179]
                    .map(|k| force(p, a, 640, seed ^ k, evaluator));
                checked.push((a, values));
            }
            entry["checks"] = json!(checked.iter().find(|x| x.0 == a).unwrap().1);
        }
        if matches!(
            mode,
            "all" | "transfer" | "widths" | "routes" | "shortlists"
        ) {
            entry["points"] = json!(
                root.children
                    .iter()
                    .map(|c| xy(c.action))
                    .collect::<Vec<_>>()
            );
        }
        out[name] = entry;
    }
    out
}

/// Locate earlier selected targets after ranking the whole board independently.
/// A hit near a cell boundary can come from a neighbouring destination.
pub(super) fn coverage(p: &Position, row: &Value, evaluator: &dyn Evaluator) -> Value {
    use vgo_search::precision::Refinement;
    let vertex = &row["vertex"];
    let coord = |i: usize| {
        vertex[i]
            .as_str()
            .expect("use vertex_pairs.py data")
            .parse::<f64>()
            .unwrap()
    };
    let target = Point::new(coord(0), coord(1));
    let cell = |q: Point| ((q.x * 128.) as usize, (q.y * 128.) as usize);
    let hits = |q: Point| q.distance(target) < 1e-4 * p.radius();
    let mut out = json!({"game":row["game"],"ply":row["ply"]});
    let root = proposals(p, row, evaluator, 512);
    for (i, c) in root.children.iter().take(512).enumerate() {
        let Action::Place(base) = c.action else {
            continue;
        };
        let patch = Patch::new(p, (128, 128), base);
        for (key, found) in [
            ("rank", cell(base) == cell(target)),
            ("offered", patch.proposals().iter().any(|q| hits(q.point))),
            ("center", hits(base)),
            ("snap", hits(patch.choose(Refinement::Snap))),
            ("ranked", hits(patch.choose(Refinement::Ranked))),
            ("zoom", hits(patch.choose(Refinement::Zoom))),
        ] {
            if found && out[key].is_null() {
                out[key] = json!(i + 1);
            }
        }
    }
    out
}

/// Score alternatives across the policy shortlist. Decimal strings allow
/// rebuilding the exact geometry later with a different feature encoder.
pub(super) fn routing_labels(
    p: &Position,
    row: &Value,
    evaluator: &dyn Evaluator,
    budget: u32,
) -> Value {
    use vgo_search::precision::Refinement;
    let seed = row["seed"].as_u64().unwrap();
    let root = proposals(p, row, evaluator, 64);
    let mut cells = Vec::new();
    for (i, c) in root.children.iter().take(64).enumerate() {
        let Action::Place(base) = c.action else {
            continue;
        };
        let patch = Patch::new(p, (128, 128), base);
        let mut moves: Vec<_> = patch.proposals().iter().map(|a| a.point).collect();
        let snap = moves.len();
        let choice = patch.choose(Refinement::Ranked);
        let ranked = moves.iter().position(|&q| q == choice).unwrap();
        if i < 8 {
            for (_, q) in patch.quadrants(patch.center, 0) {
                if !moves.contains(&q) {
                    moves.push(q);
                }
            }
            let fine = patch.choose(Refinement::Zoom);
            if !moves.contains(&fine) {
                moves.push(fine);
            }
        }
        let values: Vec<_> = moves
            .iter()
            .map(|&q| {
                let score = force(
                    p,
                    Action::Place(q),
                    budget,
                    seed ^ 0xb67eb02d131f0489,
                    evaluator,
                );
                json!([q.x.to_string(), q.y.to_string(), score])
            })
            .collect();
        cells.push(json!({"prior":c.prior,"moves":values,"snap":snap,"ranked":ranked}));
    }
    json!({"game":row["game"],"ply":row["ply"],"budget":budget,"cells":cells})
}

/// Time one-simulation searches with a frozen evaluation, excluding inference.
/// Only for timing. The child also receives the root evaluation.
pub(super) fn cpu(p: &Position, row: &Value, evaluator: &dyn Evaluator) -> Value {
    use std::{sync::Arc, time::Instant};
    use vgo_search::{Evaluation, EvaluationError, FineGrid, Policy};
    #[derive(Clone)]
    struct Frozen(Arc<Evaluation>);
    impl Policy for Frozen {
        fn logit(&self, a: Action) -> f64 {
            self.0.policy_logit(a)
        }
        fn fine_grid(&self, p: &Position, coarse: usize) -> Option<FineGrid> {
            self.0.fine_grid(p, coarse)
        }
    }
    impl Evaluator for Frozen {
        fn evaluate(&self, _: &Position) -> Result<Evaluation, EvaluationError> {
            Ok(Evaluation::new(
                self.0.current_value,
                Box::new(self.clone()),
            ))
        }
    }
    let frozen = Frozen(Arc::new(evaluator.evaluate(p).unwrap()));
    let _ = p.legal_index();
    let seed = row["seed"].as_u64().unwrap();
    let mut out = json!({"game":row["game"],"radius":p.radius()});
    let mut opts = vec![];
    for mode in [
        "ranked", "gain", "mean", "upside", "gain128", "gain256", "gain512",
    ] {
        let mut cfg = search_config(1, 16, 0., 0, 1, 321, 0., 6.);
        cfg.apply_options(&format!("gumbel=32,gumbel-refine={mode}"))
            .unwrap();
        opts.push((mode, cfg));
        out[mode] = json!(0.);
    }
    // Populate the position caches and thread-local search scratch for
    // every mode before the first timer starts.
    for &(_, cfg) in &opts {
        std::hint::black_box(search_with_evaluator(p, cfg, seed, &frozen).unwrap());
    }
    for &(name, cfg) in opts.iter().chain(opts.iter().rev()) {
        let start = Instant::now();
        for _ in 0..3 {
            std::hint::black_box(search_with_evaluator(p, cfg, seed, &frozen).unwrap());
        }
        let micros = start.elapsed().as_secs_f64() * 1e6;
        out[name] = json!(out[name].as_f64().unwrap() + micros / 6.);
    }
    out
}
