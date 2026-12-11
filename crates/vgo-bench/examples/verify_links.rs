//! Check `vgo_core::links` against the definitions, independently of A19.
//!
//! For every link of every position:
//!
//! - **Settled stretch.** Points of the shared edge strictly inside the claimed
//!   settled interval must have no legal point closer than the pair, and points
//!   strictly outside it must have one, both asked of the engine's exact
//!   `no_legal_point_closer_than`.
//! - **Cuttable.** The witness must be legal, and once played it must leave the
//!   pair with no shared edge longer than the tolerance, by the engine's cells.
//! - **Secure or permanent.** No legal point may take both ends of the edge, a
//!   cut by linearity [A18]. Candidates are a dense grid over the cut region, the
//!   points of every nearby 2r circle and every legal vertex.
//!
//! Positions are both benchmark fixtures plus random ones at 1/18, 1/28 and 1/38.
//!
//!     cargo run --release -p vgo-bench --example verify_links [-- RANDOM_PER_BOARD]

use vgo_core::{
    Color, LinkKind, Point, Position, Stone, is_legal_placement, legal_set_vertices, link_detail,
    links, no_legal_point_closer_than, planar_length,
};

const MARGIN: f64 = 1.0e-6;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn random_position(rng: &mut Rng, radius: f64, fill: f64) -> Position {
    let mut position = Position::new(radius, Vec::new(), Color::Black);
    let target = (fill / (std::f64::consts::PI * radius * radius)) as usize;
    let mut stones: Vec<Stone> = Vec::new();
    let mut tries = 0;
    while stones.len() < target && tries < 200 * target.max(1) {
        tries += 1;
        let (x, y) = (rng.next(), rng.next());
        if is_legal_placement(&position, x, y) {
            let colour = if rng.next() < 0.5 {
                Color::Black
            } else {
                Color::White
            };
            stones.push(Stone::new(x, y, colour));
            position = position.with_stones_public(stones.clone());
        }
    }
    position
}

#[derive(Default)]
struct Tally {
    links: [usize; 3],
    settled_points: usize,
    candidates: usize,
    witnesses: usize,
    failures: Vec<String>,
}

fn verify(position: &Position, tally: &mut Tally, label: &str) {
    let stones = position.stones();
    let radius = position.radius();
    let vertices = legal_set_vertices(position);
    for link in links(position) {
        let detail = link_detail(position, link.a, link.b).expect("a link has a detail");
        assert_eq!(detail.kind, link.kind);
        tally.links[link.kind as usize] += 1;
        let first = stones[link.a];
        let enemy = first.color.other();
        let (m, (ux, uy)) = (detail.midpoint, detail.normal);
        let at = |s: f64| Point::new(m.x + s * ux, m.y + s * uy);
        let (low, high) = detail.edge;
        let mut fail = |what: String| {
            tally.failures.push(format!(
                "{label}: link {}-{} {:?}: {what}",
                link.a, link.b, link.kind
            ))
        };

        // Settled interval against the engine's settled query.
        let (settled_low, settled_high) = detail.settled;
        for step in 0..=40 {
            let s = low + (high - low) * step as f64 / 40.0;
            let point = at(s);
            let owner = planar_length(point.x - first.x, point.y - first.y);
            let settled = no_legal_point_closer_than(position, point, owner, None);
            let inside = s > settled_low + MARGIN && s < settled_high - MARGIN;
            let outside = s < settled_low - MARGIN || s > settled_high + MARGIN;
            tally.settled_points += 1;
            if inside && !settled {
                fail(format!("s={s:.9} claimed settled, engine says contested"));
            }
            if outside && settled {
                fail(format!("s={s:.9} claimed contested, engine says settled"));
            }
        }

        let (a_end, b_end) = (at(low), at(high));
        let owner_a = planar_length(a_end.x - first.x, a_end.y - first.y);
        let owner_b = planar_length(b_end.x - first.x, b_end.y - first.y);
        match detail.kind {
            LinkKind::Cuttable => {
                let Some(witness) = detail.witness else {
                    fail("cuttable without a witness".into());
                    continue;
                };
                if !is_legal_placement(position, witness.x, witness.y) {
                    fail(format!("witness {witness:?} is not legal"));
                    continue;
                }
                let mut with = stones.to_vec();
                with.push(Stone::new(witness.x, witness.y, enemy));
                let after = position.with_stones_public(with);
                tally.witnesses += 1;
                if let Some(left) = link_detail(&after, link.a, link.b) {
                    let length = left.edge.1 - left.edge.0;
                    if length > 2.0 * vgo_core::COORDINATE_EPSILON {
                        fail(format!("witness leaves {length:.3e} of shared edge"));
                    }
                }
            }
            LinkKind::Secure | LinkKind::Permanent => {
                // The cut region is D(A) and D(B) together; its bounding box is
                // inside D(A)'s.
                let cuts = |p: Point| {
                    planar_length(a_end.x - p.x, a_end.y - p.y) < owner_a - MARGIN
                        && planar_length(b_end.x - p.x, b_end.y - p.y) < owner_b - MARGIN
                };
                let check = |p: Point, tally: &mut Tally| {
                    if !is_legal_placement(position, p.x, p.y) {
                        return;
                    }
                    tally.candidates += 1;
                    if cuts(p) {
                        tally.failures.push(format!(
                            "{label}: link {}-{} {:?}: legal {p:?} takes the whole edge",
                            link.a, link.b, link.kind
                        ));
                    }
                };
                let (x0, x1) = ((a_end.x - owner_a).max(0.0), (a_end.x + owner_a).min(1.0));
                let (y0, y1) = ((a_end.y - owner_a).max(0.0), (a_end.y + owner_a).min(1.0));
                let grid = 160;
                for row in 0..=grid {
                    for column in 0..=grid {
                        let p = Point::new(
                            x0 + (x1 - x0) * column as f64 / grid as f64,
                            y0 + (y1 - y0) * row as f64 / grid as f64,
                        );
                        check(p, tally);
                    }
                }
                for stone in stones {
                    if planar_length(stone.x - a_end.x, stone.y - a_end.y) > owner_a + 2.0 * radius
                    {
                        continue;
                    }
                    for step in 0..2048 {
                        let angle = std::f64::consts::TAU * step as f64 / 2048.0;
                        let reach = 2.0 * radius + 1.0e-9;
                        check(
                            Point::new(
                                stone.x + reach * angle.cos(),
                                stone.y + reach * angle.sin(),
                            ),
                            tally,
                        );
                    }
                }
                for &vertex in &vertices {
                    check(vertex, tally);
                }
            }
        }
    }
}

fn main() {
    let random: usize = std::env::args()
        .nth(1)
        .map_or(20, |n| n.parse().expect("count"));
    let mut tally = Tally::default();
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../performance/");
    for fixture in ["late-positions.txt", "positions.txt"] {
        for (number, position) in vgo_bench::load(std::path::Path::new(&format!("{root}{fixture}")))
            .iter()
            .enumerate()
        {
            verify(position, &mut tally, &format!("{fixture}#{number}"));
        }
    }
    let mut rng = Rng(0x5eed);
    for board in [18.0, 28.0, 38.0] {
        for number in 0..random {
            let fill = 0.25 + 0.5 * rng.next();
            let position = random_position(&mut rng, 1.0 / board, fill);
            verify(
                &position,
                &mut tally,
                &format!("random 1/{board} #{number}"),
            );
        }
    }
    println!(
        "links: {} cuttable, {} secure, {} permanent; {} edge points checked against the settled query, {} witnesses played, {} legal candidates tried",
        tally.links[0],
        tally.links[1],
        tally.links[2],
        tally.settled_points,
        tally.witnesses,
        tally.candidates
    );
    let mut kinds: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for failure in &tally.failures {
        let tail = failure.rsplit(": ").next().unwrap_or("");
        let kind: String = tail
            .chars()
            .map(|c| {
                if c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' {
                    '#'
                } else {
                    c
                }
            })
            .collect();
        *kinds.entry(kind).or_default() += 1;
    }
    for (kind, count) in &kinds {
        println!("{count:>6}  {kind}");
    }
    for failure in tally.failures.iter().take(5) {
        println!("FAIL {failure}");
    }
    println!("{} failures", tally.failures.len());
    std::process::exit(i32::from(!tally.failures.is_empty()));
}
