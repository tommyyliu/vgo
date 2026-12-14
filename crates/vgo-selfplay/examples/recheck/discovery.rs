//! After a standard search, vary the source of 32 moves, holding the
//! screening, comparison and scoring searches fixed across sources.
use serde_json::{Value, json};
use vgo_core::{
    Point, Position, is_legal_placement, legal_set_vertices, nearest_legal_placement_with,
};
use vgo_raster::{RasterConfig, action_pixel};
use vgo_search::{Action, Evaluator, GumbelConfig, SearchResult, search_with_evaluator};
use vgo_selfplay::generation::search_config;

const WIDTH: usize = 32;

pub(super) struct Trial<'a> {
    pub position: &'a Position,
    pub evaluator: &'a dyn Evaluator,
    pub seed: u64,
    pub budget: u32,
    pub seeds: [u64; 2],
    pub force: &'a dyn Fn(Action, u32, u64) -> f64,
}

fn distance(a: Action, b: Action) -> f64 {
    match (a, b) {
        (Action::Place(x), Action::Place(y)) => (x.x - y.x).hypot(x.y - y.y),
        (Action::Pass, Action::Pass) => 0.0,
        _ => f64::INFINITY,
    }
}

fn spaced(pool: &[Action], radius: f64) -> Vec<Action> {
    let mut moves = vec![];
    for factor in [1.0, 0.5, 0.25, 0.0] {
        for &a in pool {
            if moves.iter().all(|&b| distance(a, b) > factor * radius) {
                moves.push(a);
                if moves.len() == WIDTH {
                    return moves;
                }
            }
        }
    }
    moves
}

fn refinements(p: &Position, anchors: &[Point], vertices: &[Point]) -> Vec<Action> {
    let mut moves = vec![];
    // Interleave the anchors so a blocked direction does not exclude an anchor.
    for i in 0..32 {
        let angle = std::f64::consts::TAU * (f64::from(i % 8) / 8.0 + f64::from(i / 8) / 32.0);
        let step = if i % 2 == 0 { 0.10 } else { 0.30 } * p.radius();
        for a in anchors {
            let q = Point::new(a.x + step * angle.cos(), a.y + step * angle.sin());
            let snap = nearest_legal_placement_with(p, q, Some(vertices));
            let m = Action::Place(snap.point);
            if snap.legal
                && distance(m, Action::Place(*a)) > 1e-9
                && moves.iter().all(|&b| distance(m, b) > 1e-9)
            {
                moves.push(m);
                if moves.len() == WIDTH {
                    return moves;
                }
            }
        }
    }
    moves
}

fn cell(a: Action) -> usize {
    match a {
        Action::Place(p) => action_pixel(p.x, p.y, RasterConfig::square(128)),
        Action::Pass => 128 * 128,
    }
}

fn point(a: Action) -> Option<[f64; 2]> {
    match a {
        Action::Place(p) => Some([p.x, p.y]),
        Action::Pass => None,
    }
}

impl Trial<'_> {
    fn fresh_pool(&self) -> Vec<Action> {
        // widen_gumbel stores candidates in descending draw-score order. One
        // simulation builds the pool. An unconsidered pass is appended last.
        let mut config = search_config(1, 16, 0.0, 0, 1, 321, 0.0, 6.0);
        config.gumbel = Some(GumbelConfig {
            considered: 256,
            noise_scale: 1.0,
            ..GumbelConfig::play()
        });
        search_with_evaluator(
            self.position,
            config,
            self.seed ^ 0xc0ac29b7c97c50dd,
            self.evaluator,
        )
        .unwrap()
        .children
        .into_iter()
        .take(256)
        .map(|c| c.action)
        .collect()
    }

    pub(super) fn run(&self, row: &Value, root: &SearchResult, finalist: usize) -> Value {
        let p = self.position;
        let prior = self.evaluator.evaluate(p).unwrap();
        let incumbent = root.children[finalist].action;
        let policy = root.completed_q_policy.as_ref().unwrap();
        let original: Vec<_> = root
            .children
            .iter()
            .filter(|c| c.visits > 0)
            .map(|c| c.action)
            .collect();
        assert_eq!(original.len(), WIDTH);
        let mut order: Vec<_> = (0..root.children.len()).collect();
        order.sort_by(|&i, &j| {
            root.children[j]
                .visits
                .cmp(&root.children[i].visits)
                .then(policy[j].total_cmp(&policy[i]))
        });
        let anchors: Vec<_> = order
            .iter()
            .filter_map(|&i| match root.children[i].action {
                Action::Place(a) => Some(a),
                Action::Pass => None,
            })
            .take(4)
            .collect();
        let vertices = legal_set_vertices(p);
        let local = refinements(p, &anchors, &vertices);
        let mut geometry: Vec<_> = vertices
            .iter()
            .filter(|a| is_legal_placement(p, a.x, a.y))
            .copied()
            .map(Action::Place)
            .collect();
        geometry.sort_by(|&a, &b| prior.policy_logit(b).total_cmp(&prior.policy_logit(a)));
        geometry.truncate(WIDTH);
        let pool = self.fresh_pool();
        let diverse = spaced(&pool, p.radius());
        let fresh = pool[..WIDTH].to_vec();
        let mut arms = json!({});
        // Cache scores by exact action. No estimates from the original root
        // feed into screening. Each stage has its own seed.
        let mut cache = Vec::<(Action, u32, u64, f64)>::new();
        let mut score = |a: Action, n: u32, s: u64| {
            if let Some(x) = cache.iter().find(|x| x.0 == a && x.1 == n && x.2 == s) {
                return x.3;
            }
            let q = (self.force)(a, n, s);
            cache.push((a, n, s, q));
            q
        };
        let decide = self.seed ^ 0x243f6a8885a308d3;
        let incumbent_q = score(incumbent, 256, decide);
        let checks = self.seeds.map(|s| score(incumbent, self.budget, s));
        for (name, mut moves) in [
            ("original", original),
            ("fresh", fresh),
            ("diverse", diverse),
            ("local", local),
            ("vertices", geometry),
        ] {
            let native = moves.len();
            for &a in &pool {
                if moves.len() == WIDTH {
                    break;
                }
                if !moves.contains(&a) {
                    moves.push(a);
                }
            }
            assert_eq!(moves.len(), WIDTH);
            let first: Vec<_> = moves
                .iter()
                .map(|&a| score(a, 16, self.seed ^ 0xb7e151628aed2a6b))
                .collect();
            let mut indices: Vec<_> = (0..WIDTH).collect();
            indices.sort_by(|&i, &j| first[j].total_cmp(&first[i]));
            let mut second = [None; WIDTH];
            for &i in &indices[..4] {
                second[i] = Some(score(moves[i], 96, self.seed ^ 0x9e3779b97f4a7c15));
            }
            let winner = *indices[..4]
                .iter()
                .max_by(|&&i, &&j| {
                    second[i]
                        .unwrap()
                        .total_cmp(&second[j].unwrap())
                        .then(j.cmp(&i))
                })
                .unwrap();
            let a = moves[winner];
            let q = score(a, 256, decide);
            let eval = self.seeds.map(|s| score(a, self.budget, s));
            let mut arm = json!({"points":moves.iter().copied().map(point).collect::<Vec<_>>(),
                "native":native,"first":first,"second":second,"winner":winner,
                "decision":q,"checks":eval,"cell":cell(a)});
            if matches!(name, "local" | "vertices") && winner < native {
                let k = cell(a);
                let center = Point::new(
                    ((k % 128) as f64 + 0.5) / 128.0,
                    ((k / 128) as f64 + 0.5) / 128.0,
                );
                let snapped = nearest_legal_placement_with(p, center, Some(&vertices));
                if snapped.legal {
                    let b = Action::Place(snapped.point);
                    arm["projected"] = json!({"point":point(b),"same_cell":cell(b)==k,
                        "checks":self.seeds.map(|s|score(b,self.budget,s))});
                }
            }
            arms[name] = arm;
        }
        json!({"game":row["game"],"ply":row["ply"],"budget":self.budget,
            "incumbent":{"point":point(incumbent),"cell":cell(incumbent),"decision":incumbent_q,"checks":checks},
            "arms":arms})
    }
}
