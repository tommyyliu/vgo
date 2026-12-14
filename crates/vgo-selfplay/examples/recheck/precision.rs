//! Measure within-cell alternatives on existing replay positions.
use serde_json::{Value, json};
use vgo_core::{Color, Phase, Point, Position};
use vgo_search::{
    Action, Evaluator, GumbelConfig,
    precision::{Patch, local_features},
    search_with_evaluator,
};
use vgo_selfplay::generation::search_config;

fn force(p: &Position, a: Action, n: u32, seed: u64, evaluator: &dyn Evaluator) -> f64 {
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
    for (name, refinement) in [
        ("center", Refinement::Center),
        ("snap", Refinement::Snap),
        ("ranked", Refinement::Ranked),
        ("zoom", Refinement::Zoom),
    ] {
        if mode != "all" && mode != name {
            continue;
        }
        let mut config = search_config(budget, 16, 0., 0, 4, 321, 0., 6.);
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
        if mode == "all" {
            if !checked.iter().any(|x| x.0 == a) {
                let values = [0x9b05688c2b3e6c1f_u64, 0x5be0cd19137e2179]
                    .map(|k| force(p, a, 640, seed ^ k, evaluator));
                checked.push((a, values));
            }
            entry["checks"] = json!(checked.iter().find(|x| x.0 == a).unwrap().1);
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
