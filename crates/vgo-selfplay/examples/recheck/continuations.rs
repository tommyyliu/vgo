//! Play out three first moves with the same continuation policy and seed.
use serde_json::{Value, json};
use vgo_core::{Color, Phase, Point, Position, is_legal_placement, legal_set_vertices};
use vgo_search::{Action, Evaluator, GumbelConfig, search_with_evaluator};
use vgo_selfplay::{award_by_area, generation::search_config, play_game};

fn decode(v: &Value) -> Action {
    if v.is_null() {
        return Action::Pass;
    }
    let f = |v: &Value| v.as_str().unwrap().parse().unwrap();
    Action::Place(Point::new(f(&v[0]), f(&v[1])))
}

// A small feasible step towards open space. Check whether the estimate
// vanishes immediately when a move stops touching the constraints exactly.
fn nudge(p: &Position, a: Point) -> Option<Point> {
    let step = p.radius() * 1e-4;
    let clearance = |q: Point| {
        let wall = q.x.min(q.y).min(1.0 - q.x).min(1.0 - q.y) - p.radius();
        p.stones()
            .iter()
            .map(|s| (s.x - q.x).hypot(s.y - q.y) - 2.0 * p.radius())
            .fold(wall, f64::min)
    };
    (0..64)
        .map(|i| {
            let angle = std::f64::consts::TAU * f64::from(i) / 64.0;
            Point::new(a.x + step * angle.cos(), a.y + step * angle.sin())
        })
        .filter(|&q| clearance(q) > 1e-10 && is_legal_placement(p, q.x, q.y))
        .max_by(|&x, &y| clearance(x).total_cmp(&clearance(y)))
}

pub(super) fn run(p: &Position, row: &Value, evaluator: &dyn Evaluator, budget: u32) -> Value {
    let seed = row["seed"].as_u64().unwrap();
    let sign = if p.to_move() == Color::Black {
        1.0
    } else {
        -1.0
    };
    let remaining =
        u32::try_from(row["cap"].as_u64().unwrap() - row["ply"].as_u64().unwrap() - 1).unwrap();
    let mut config = search_config(budget, 16, 0.0, 0, 4, 321, 0.0, 6.0);
    config.gumbel = Some(GumbelConfig::play());
    let mut result = json!({"game":row["game"],"ply":row["ply"],"budget":budget});
    let Action::Place(vertex) = decode(&row["vertex"]) else {
        panic!("missing vertex")
    };
    assert!(legal_set_vertices(p).contains(&vertex));
    if let Some(q) = nudge(p, vertex) {
        let next = Action::Place(q).apply(p);
        let checks = [seed ^ 0xa54ff53a5f1d36f1, seed ^ 0x510e527fade682d1].map(|s| {
            sign * if next.position.phase() == Phase::Finished {
                next.analysis.outcome.black_utility()
            } else {
                search_with_evaluator(
                    &next.position,
                    search_config(640, 16, 0.0, 0, 4, 321, 0.0, 6.0),
                    s,
                    evaluator,
                )
                .unwrap()
                .root_black_value()
            }
        });
        result["nudge"] = json!({"checks":checks,"point":[q.x,q.y]});
    }
    for key in ["vertex", "projected", "incumbent"] {
        let first = decode(&row[key]).apply(p);
        let captures = first
            .removed
            .iter()
            .filter(|s| s.color != p.to_move())
            .count();
        let self_captures = first.removed.len() - captures;
        let immediate = first.analysis.outcome;
        let (score, plies, capped) = if first.position.phase() == Phase::Finished || remaining == 0
        {
            (immediate, 1, first.position.phase() != Phase::Finished)
        } else {
            let game = play_game(
                first.position,
                remaining,
                None,
                |pos, _| search_with_evaluator(pos, config, seed ^ 0xd1310ba698dfb5ac, evaluator),
                |_| {},
            )
            .unwrap();
            (
                game.outcome
                    .unwrap_or_else(|| award_by_area(&game.final_position)),
                game.stats.plies + 1,
                game.outcome.is_none(),
            )
        };
        result[key] = json!({"utility":sign*score.black_utility(),"margin":sign*score.black_utility()*score.margin,
            "immediate":sign*immediate.black_utility()*immediate.margin,"plies":plies,"capped":capped,
            "captures":captures,"self_captures":self_captures});
    }
    result
}
