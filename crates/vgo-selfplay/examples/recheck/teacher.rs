//! Preserve the exact search actions alongside the ordinary cell targets.
//! Reanalysis only. No changes to the production replay format.
use super::precision::force;
use serde_json::{Value, json};
use vgo_core::{Color, Point, Position};
use vgo_search::{
    Action, Evaluator, GumbelConfig,
    precision::{Patch, Refinement, routing::Routing},
    search_at_ply,
};
use vgo_selfplay::generation::search_config;

fn exact(q: Point) -> [String; 2] {
    [q.x.to_string(), q.y.to_string()]
}

pub(super) fn run(p: &Position, row: &Value, evaluator: &dyn Evaluator, budget: u32) -> Value {
    let seed = row["seed"].as_u64().unwrap();
    let ply = row["ply"].as_u64().unwrap().try_into().unwrap();
    let sign = if p.to_move() == Color::Black { 1. } else { -1. };
    let search = |n, width, refinement| {
        let mut config = search_config(n, 16, 1., 30, 4, 321, 0.1, 6.);
        config.gumbel = Some(GumbelConfig {
            considered: width,
            refinement,
            noise_scale: 1.,
            ..GumbelConfig::play()
        });
        search_at_ply(p, config, seed, evaluator, ply).unwrap()
    };
    // Replay the same noise stream to recover the unrefined proposals.
    let original = search(1, 256, Refinement::Center);
    let mut sources = vec![];
    for (i, c) in original.children.iter().enumerate() {
        if let Action::Place(base) = c.action {
            let patch = Patch::new(p, (128, 128), base);
            let point = patch.choose(Refinement::Ranked);
            sources.push((i + 1, base, point));
        }
    }
    let mut checked = Vec::<(Action, [f64; 2])>::new();
    let mut verify = |a: Action| {
        if let Some((_, values)) = checked.iter().find(|(q, _)| *q == a) {
            return *values;
        }
        let values = [0x9b05688c2b3e6c1f_u64, 0x5be0cd19137e2179]
            .map(|k| force(p, a, 640, seed ^ k, evaluator));
        checked.push((a, values));
        values
    };
    let mut out = json!({"schema":"vo.precision.v1","game":row["game"],"ply":ply,"seed":seed,"model":row["model"],"budget":budget});
    for (name, refinement) in [
        ("ranked", Refinement::Ranked),
        ("gain256", Refinement::Routed(Routing::Gain(256))),
    ] {
        let root = search(budget, 32, refinement);
        let pi = root.completed_q_policy.as_ref().unwrap();
        let target = (0..pi.len())
            .max_by(|&a, &b| pi[a].total_cmp(&pi[b]).then(b.cmp(&a)))
            .unwrap();
        let played = root
            .children
            .iter()
            .position(|c| c.action == root.action)
            .unwrap();
        let mut decoded = Action::Pass;
        let mut candidates = vec![];
        for (i, c) in root.children.iter().enumerate() {
            let mut entry = json!({"prior":c.prior,"visits":c.visits,"q":sign*c.black_value,"pi":pi[i],"cell":16384,"point":null});
            if let Action::Place(q) = c.action {
                let &(rank, base, _) = sources
                    .iter()
                    .find(|(_, _, a)| *a == q)
                    .expect("routed action absent from replayed proposal stream");
                let patch = Patch::new(p, (128, 128), base);
                let alternatives: Vec<_> = patch
                    .proposals()
                    .iter()
                    .map(|a| json!([exact(a.point), a.aliases]))
                    .collect();
                entry["point"] = json!(exact(q));
                entry["cell"] = json!((q.x * 128.) as usize + 128 * (q.y * 128.) as usize);
                entry["rank"] = json!(rank);
                entry["options"] = json!(alternatives);
                if i == target {
                    decoded = Action::Place(base);
                }
            }
            candidates.push(entry);
        }
        out[name] = json!({"candidates":candidates,"played":played,"target":target,
            "checks":verify(root.children[target].action),"decoded_checks":verify(decoded)});
    }
    out
}

/// Each searched move owns its own target even if another occupies its cell.
/// Zero aliases means this export did not enumerate the queries.
pub(super) fn cuts(p: &Position, row: &Value, evaluator: &dyn Evaluator, budget: u32) -> Value {
    use vgo_search::{CandidateSource, precision::vertices::VertexSource};
    let seed = row["seed"].as_u64().unwrap();
    let ply = row["ply"].as_u64().unwrap().try_into().unwrap();
    let sign = if p.to_move() == Color::Black { 1. } else { -1. };
    let mut config = search_config(budget, 16, 1., 30, 4, 321, 0.1, 6.);
    config.gumbel = Some(GumbelConfig {
        considered: 32,
        noise_scale: 1.,
        refinement: Refinement::Routed(Routing::Gain(256)),
        vertices: 8,
        vertex_source: VertexSource::Cuts,
        ..GumbelConfig::play()
    });
    let root = search_at_ply(p, config, seed, evaluator, ply).unwrap();
    let pi = root.completed_q_policy.as_ref().unwrap();
    let target = (0..pi.len())
        .max_by(|&a, &b| pi[a].total_cmp(&pi[b]).then(b.cmp(&a)))
        .unwrap();
    let played = root
        .children
        .iter()
        .position(|c| c.action == root.action)
        .unwrap();
    let mut candidates = vec![];
    for (i, c) in root.children.iter().enumerate() {
        let cut = c.source == CandidateSource::LegalVertex;
        let mut entry = json!({"cut":cut,"prior":c.prior,"visits":c.visits,"q":sign*c.black_value,"pi":pi[i],"cell":16384,"point":null});
        if let Action::Place(q) = c.action {
            entry["point"] = json!(exact(q));
            entry["cell"] = json!((q.x * 128.) as usize + 128 * (q.y * 128.) as usize);
            // Store searched placements only. The full set of unsearched
            // snap alternatives is available in the paired routing record.
            entry["options"] = json!([[exact(q), 0]]);
        }
        candidates.push(entry);
    }
    let checks = [0x9b05688c2b3e6c1f_u64, 0x5be0cd19137e2179]
        .map(|k| force(p, root.children[target].action, 640, seed ^ k, evaluator));
    json!({"schema":"vo.cuts.v1","game":row["game"],"ply":ply,"seed":seed,"model":row["model"],"budget":budget,
        "cuts":{"candidates":candidates,"target":target,"played":played,"checks":checks}})
}
