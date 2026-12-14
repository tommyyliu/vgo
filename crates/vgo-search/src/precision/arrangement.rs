//! Every distinct way the mover's next stone can cut the opponent's links.
//!
//! A placement takes the whole shared edge of a link, and so cuts it, exactly
//! when it lies strictly inside both disks centred on the edge's ends that pass
//! through the pair [A18] (`vgo_core::takes_edge`). Only cuttable links have
//! legal points inside both. So the set of links a stone cuts is constant on
//! each face of the arrangement of those disks, intersected with the legal set,
//! and every distinct cut set is one face or more.
//!
//! The faces are found by probing: points just off every crossing of a disk
//! with another disk, a stone's exclusion circle or the inset wall, and just
//! off the midpoint of every arc between crossings, at several distances.
//! Probes too close to a circle for the arithmetic to place them are dropped,
//! and each link's witness is added as an exact probe so a cut that only a
//! single point achieves is not lost. Checked against dense uniform sampling
//! with full Voronoi recomputation in `examples/effect_classes.rs`.
use crate::FineGrid;
use std::collections::{HashMap, HashSet};
use vgo_core::{LinkDetail, Point, Position, is_legal_placement, takes_edge};

const OFFSETS: [f64; 4] = [1e-6, 1e-5, 1e-4, 1e-3];
const AMBIGUOUS: f64 = 3e-7;

struct Link {
    detail: LinkDetail,
    half: f64,
}

impl Link {
    fn disks(&self) -> [(Point, f64); 2] {
        let d = &self.detail;
        [d.edge.0, d.edge.1].map(|s| {
            (
                Point::new(d.midpoint.x + s * d.normal.0, d.midpoint.y + s * d.normal.1),
                self.half.hypot(s),
            )
        })
    }
}

fn crossings(c0: Point, r0: f64, c1: Point, r1: f64) -> Vec<Point> {
    let (dx, dy) = (c1.x - c0.x, c1.y - c0.y);
    let d = dx.hypot(dy);
    if d < 1e-12 || d > r0 + r1 || d < (r0 - r1).abs() {
        return vec![];
    }
    let a = (r0 * r0 - r1 * r1 + d * d) / (2.0 * d);
    let h = (r0 * r0 - a * a).max(0.0).sqrt();
    let (mx, my) = (c0.x + a * dx / d, c0.y + a * dy / d);
    vec![
        Point::new(mx - h * dy / d, my + h * dx / d),
        Point::new(mx + h * dy / d, my - h * dx / d),
    ]
}

fn unit(from: Point, to: Point) -> (f64, f64) {
    let (x, y) = (to.x - from.x, to.y - from.y);
    let l = x.hypot(y).max(1e-300);
    (x / l, y / l)
}

/// Where a circle meets the four inset walls, each with the wall's inward normal.
fn wall_crossings(c: Point, rad: f64, r: f64) -> Vec<(Point, (f64, f64))> {
    let mut out = vec![];
    for (vertical, line, inward) in [
        (true, r, 1.0),
        (true, 1.0 - r, -1.0),
        (false, r, 1.0),
        (false, 1.0 - r, -1.0),
    ] {
        let (along, across) = if vertical { (c.y, c.x) } else { (c.x, c.y) };
        let h2 = rad * rad - (line - across).powi(2);
        if h2 < 0.0 {
            continue;
        }
        for t in [along - h2.sqrt(), along + h2.sqrt()] {
            let (q, n) = if vertical {
                (Point::new(line, t), (inward, 0.0))
            } else {
                (Point::new(t, line), (0.0, inward))
            };
            out.push((q, n));
        }
    }
    out
}

fn probes(position: &Position, disks: &[(Point, f64)]) -> Vec<Point> {
    let r = position.radius();
    let exclusion: Vec<(Point, f64)> = position
        .stones()
        .iter()
        .map(|s| (Point::new(s.x, s.y), 2.0 * r))
        .collect();
    let mut out = vec![];
    let mut around = |q: Point, a: (f64, f64), b: (f64, f64), both: bool| {
        for step in OFFSETS {
            for sa in [-1.0, 1.0] {
                for sb in [-1.0, 1.0] {
                    if sb < 0.0 && !both {
                        continue;
                    }
                    out.push(Point::new(
                        q.x + step * (sa * a.0 + sb * b.0),
                        q.y + step * (sa * a.1 + sb * b.1),
                    ));
                }
            }
        }
    };
    for (i, &(c, rad)) in disks.iter().enumerate() {
        for &(d, e) in &disks[i + 1..] {
            for q in crossings(c, rad, d, e) {
                around(q, unit(c, q), unit(d, q), true);
            }
        }
        for &(s, e) in &exclusion {
            for q in crossings(c, rad, s, e) {
                around(q, unit(c, q), unit(s, q), false);
            }
        }
        for (q, n) in wall_crossings(c, rad, r) {
            around(q, unit(c, q), n, false);
        }
    }
    // Arc midpoints, for faces whose corners are all illegal.
    for &(c, rad) in disks {
        let mut angles: Vec<f64> = vec![0.0, 1.5, 3.0, -1.5];
        for &(d, e) in disks.iter().chain(&exclusion) {
            for q in crossings(c, rad, d, e) {
                angles.push((q.y - c.y).atan2(q.x - c.x));
            }
        }
        for (q, _) in wall_crossings(c, rad, r) {
            angles.push((q.y - c.y).atan2(q.x - c.x));
        }
        angles.sort_by(f64::total_cmp);
        angles.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        for k in 0..angles.len() {
            let next = angles
                .get(k + 1)
                .copied()
                .unwrap_or(angles[0] + std::f64::consts::TAU);
            let mid = 0.5 * (angles[k] + next);
            for step in OFFSETS {
                for f in [1.0 - step / rad, 1.0 + step / rad] {
                    out.push(Point::new(
                        c.x + f * rad * mid.cos(),
                        c.y + f * rad * mid.sin(),
                    ));
                }
            }
        }
    }
    out
}

/// Which point stands for a cut set. Every point of a face makes the same
/// cut, but not the same next move possible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Representative {
    /// The probe farthest from every disk boundary: the middle of the face.
    Deep,
    /// The probe closest to touching a stone or the inset wall: a solid cut.
    Contact,
}

/// One point for each distinct set of the opponent's links that the mover can
/// cut with a single stone and that no legal grid placement cuts.
#[must_use]
pub fn uncovered_cut_sets(
    position: &Position,
    grid: &FineGrid,
    representative: Representative,
) -> Vec<Point> {
    let mover = position.to_move();
    let stones = position.stones();
    let links: Vec<Link> = vgo_core::cut_witnesses(position)
        .into_iter()
        .filter(|(l, _)| stones[l.a].color != mover)
        .map(|(l, detail)| {
            let (a, b) = (stones[l.a], stones[l.b]);
            Link {
                detail,
                half: (a.x - b.x).hypot(a.y - b.y) / 2.0,
            }
        })
        .collect();
    if links.is_empty() {
        return vec![];
    }
    let disks: Vec<(Point, f64)> = links.iter().flat_map(Link::disks).collect();
    let key = |q: Point| -> Vec<u32> {
        links
            .iter()
            .enumerate()
            .filter(|(_, l)| takes_edge(&l.detail, l.half, q))
            .map(|(i, _)| i as u32)
            .collect()
    };
    let margin = |q: Point| {
        disks
            .iter()
            .map(|(c, rad)| ((q.x - c.x).hypot(q.y - c.y) - rad).abs())
            .fold(f64::INFINITY, f64::min)
    };
    let covered: HashSet<Vec<u32>> = grid
        .legal_placements()
        .into_iter()
        .map(key)
        .filter(|k| !k.is_empty())
        .collect();
    let mut classes: HashMap<Vec<u32>, (f64, Point)> = HashMap::new();
    let mut offer = |q: Point, depth: f64| {
        let k = key(q);
        if k.is_empty() || covered.contains(&k) {
            return;
        }
        let entry = classes.entry(k).or_insert((f64::NEG_INFINITY, q));
        if depth > entry.0 {
            *entry = (depth, q);
        }
    };
    let legal = |q: &Point| {
        (0.0..=1.0).contains(&q.x)
            && (0.0..=1.0).contains(&q.y)
            && is_legal_placement(position, q.x, q.y)
    };
    let r = position.radius();
    // Higher is preferred. Contact: minus the gap to the nearest stone or wall.
    let preference = |q: Point, depth: f64| match representative {
        Representative::Deep => depth,
        Representative::Contact => {
            let stone = stones
                .iter()
                .map(|s| (q.x - s.x).hypot(q.y - s.y) - 2.0 * r)
                .fold(f64::INFINITY, f64::min);
            let wall = (q.x - r).min(1.0 - r - q.x).min(q.y - r).min(1.0 - r - q.y);
            -stone.min(wall)
        }
    };
    for q in probes(position, &disks) {
        if !legal(&q) {
            continue;
        }
        let depth = margin(q);
        if depth > AMBIGUOUS {
            offer(q, preference(q, depth));
        }
    }
    // Exact witnesses: a tight cut may be a single point, on a boundary.
    for l in &links {
        if let Some(w) = l.detail.witness
            && legal(&w)
        {
            offer(w, preference(w, 0.0));
        }
    }
    let mut out: Vec<(Vec<u32>, Point)> = classes.into_iter().map(|(k, (_, q))| (k, q)).collect();
    // Deterministic order: by the links cut.
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out.into_iter().map(|(_, q)| q).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vgo_core::{Color, Stone};

    fn key(p: &Position, q: Point) -> Vec<(u64, u64)> {
        let stones = p.stones();
        let mut k: Vec<(u64, u64)> = vgo_core::cut_witnesses(p)
            .into_iter()
            .filter(|(l, _)| stones[l.a].color != p.to_move())
            .filter(|(l, d)| {
                let (a, b) = (stones[l.a], stones[l.b]);
                takes_edge(d, (a.x - b.x).hypot(a.y - b.y) / 2.0, q)
            })
            .map(|(l, _)| (l.a as u64, l.b as u64))
            .collect();
        k.sort_unstable();
        k
    }

    fn random_boards(count: usize) -> Vec<Position> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unit = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..count)
            .map(|i| {
                let radius = 0.03 + 0.02 * unit();
                let mut stones: Vec<Stone> = vec![];
                for j in 0..45 {
                    let (x, y) = (unit(), unit());
                    let p = Position::new(radius, stones.clone(), Color::Black);
                    if is_legal_placement(&p, x, y) {
                        let c = if (j + i) % 2 == 0 {
                            Color::Black
                        } else {
                            Color::White
                        };
                        stones.push(Stone::new(x, y, c));
                    }
                }
                Position::new(radius, stones, Color::Black)
            })
            .collect()
    }

    #[test]
    fn every_uncovered_cut_set_found_by_sampling_is_offered_and_none_else() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut unit = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut found = 0;
        let mut multi = 0;
        for p in random_boards(12) {
            let grid = FineGrid::build(&p, 16, 16, 2, |_, _| 0.0);
            let covered: HashSet<_> = grid
                .legal_placements()
                .into_iter()
                .map(|q| key(&p, q))
                .collect();
            let offered: Vec<_> = uncovered_cut_sets(&p, &grid, Representative::Deep)
                .into_iter()
                .map(|q| {
                    assert!(is_legal_placement(&p, q.x, q.y));
                    let k = key(&p, q);
                    assert!(!k.is_empty() && !covered.contains(&k), "{q:?} {k:?}");
                    k
                })
                .collect();
            let mut disks = vec![];
            let stones = p.stones();
            for (l, d) in vgo_core::cut_witnesses(&p) {
                if stones[l.a].color != p.to_move() {
                    let (a, b) = (stones[l.a], stones[l.b]);
                    let link = Link {
                        detail: d,
                        half: (a.x - b.x).hypot(a.y - b.y) / 2.0,
                    };
                    disks.extend(link.disks());
                }
            }
            for _ in 0..20_000 {
                let q = Point::new(unit(), unit());
                let clear = disks
                    .iter()
                    .all(|(c, r)| ((q.x - c.x).hypot(q.y - c.y) - r).abs() > 1e-5);
                if !clear || !is_legal_placement(&p, q.x, q.y) {
                    continue;
                }
                let k = key(&p, q);
                if k.is_empty() || covered.contains(&k) {
                    continue;
                }
                assert!(
                    offered.contains(&k),
                    "sampled {q:?} cuts {k:?}, not offered"
                );
                found += 1;
                multi += usize::from(k.len() >= 2);
            }
        }
        // The check means something only if sampling hit uncovered sets,
        // including some that cut more than one link.
        assert!(found > 100 && multi > 10, "{found} {multi}");
    }
}
