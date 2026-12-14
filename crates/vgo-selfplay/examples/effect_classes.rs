//! How many distinct immediate graph effects can the mover's next stone have,
//! and which move sources reach each?
//!
//! The effect of a stone at `q` is its signature: the same-colour links of
//! either side that disappear, and the mover's stones whose cells it touches.
//! Captures and settledness are left out; this is the Voronoi graph only.
//!
//! A stone at `q` takes part of stone `x`'s cell exactly when `q` is strictly
//! inside the disk centred at some vertex `v` of that cell with radius
//! `|v - x|`: a half-plane meets a convex polygon iff it holds a vertex. So
//! the signature is constant on each face of the arrangement of those disks,
//! intersected with the legal set. The enumerator proposes points just inside
//! every face that has a vertex: circle-circle and circle-boundary crossings,
//! each nudged into the faces around it, legal-set vertices, and a ring of
//! points just inside and outside every circle.
//!
//! Sources, as bits: 1 uniform legal samples, 2 grid placements (128, the
//! policy's moves), 4 enumerator, 8 cut witnesses, 16 legal-set vertices.
//!
//! Reads position JSONL on stdin; writes one JSON line per position.
//! `DEBUG_POINT=game,x,y` prints the containment pattern and signature of one
//! point, and the enumerated points that share its pattern, to stderr.
#![forbid(unsafe_code)]
#[path = "recheck/board.rs"]
mod board;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use vgo_core::{
    Color, EdgeSource, Point, Position, Stone, cut_witnesses, is_legal_placement,
    legal_set_vertices, voronoi_geometry,
};
use vgo_search::FineGrid;

/// Probe offsets from a boundary. The smallest reaches thin faces; the larger
/// ones reach deep into wide faces, away from every other boundary.
const OFFSETS: [f64; 4] = [1e-6, 1e-5, 1e-4, 1e-3];
/// A probe this close to a circle is on neither side as far as the Voronoi
/// arithmetic is concerned, so it says nothing about either face.
const AMBIGUOUS: f64 = 3e-7;
const UNIFORM: usize = 20_000;

/// Removed links (enemy, own) and the mover's stones the new cell touches.
type Signature = (Vec<(u32, u32)>, Vec<(u32, u32)>, Vec<u32>);

struct Base<'a> {
    position: &'a Position,
    mover: Color,
    pairs: HashSet<(u32, u32)>,
}

fn same_colour_pairs(
    stones: &[Stone],
    cells: &[std::sync::Arc<vgo_core::Cell>],
    n: usize,
) -> HashSet<(u32, u32)> {
    let mut pairs = HashSet::new();
    for (i, cell) in cells.iter().enumerate().take(n) {
        for edge in &cell.edges {
            if let Some(EdgeSource::Bisector { other, .. }) = edge.source
                && other < n
                && other != i
                && stones[i].color == stones[other].color
            {
                pairs.insert((i.min(other) as u32, i.max(other) as u32));
            }
        }
    }
    pairs
}

fn signature(base: &Base, q: Point) -> Signature {
    let n = base.position.stones().len();
    let mut stones = base.position.stones().to_vec();
    stones.push(Stone::new(q.x, q.y, base.mover));
    let after = base.position.with_stones_public(stones);
    let geometry = voronoi_geometry(&after);
    let cells = &geometry.cells;
    let now = same_colour_pairs(after.stones(), cells, n);
    let mut enemy = vec![];
    let mut own = vec![];
    for &pair in &base.pairs {
        if !now.contains(&pair) {
            if after.stones()[pair.0 as usize].color == base.mover {
                own.push(pair);
            } else {
                enemy.push(pair);
            }
        }
    }
    enemy.sort_unstable();
    own.sort_unstable();
    let mut joins: Vec<u32> = cells[n]
        .edges
        .iter()
        .filter_map(|e| match e.source {
            Some(EdgeSource::Bisector { other, .. })
                if other < n && after.stones()[other].color == base.mover =>
            {
                Some(other as u32)
            }
            _ => None,
        })
        .collect();
    joins.sort_unstable();
    joins.dedup();
    (enemy, own, joins)
}

/// Disks whose arrangement decides the signature: every vertex of the mover's
/// cells, and the ends of the opponent's same-colour edges.
fn circles(p: &Position, mover: Color) -> Vec<(Point, f64)> {
    let geometry = voronoi_geometry(p);
    let stones = p.stones();
    let mut seen = HashSet::new();
    let mut out = vec![];
    let mut add = |v: Point, x: Stone| {
        let r = (v.x - x.x).hypot(v.y - x.y);
        let key = (
            (v.x * 1e9).round() as i64,
            (v.y * 1e9).round() as i64,
            (r * 1e9).round() as i64,
        );
        if r > 0.0 && seen.insert(key) {
            out.push((v, r));
        }
    };
    for (i, cell) in geometry.cells.iter().enumerate() {
        if stones[i].color == mover {
            for &v in &cell.polygon {
                add(v, stones[i]);
            }
        } else {
            for e in &cell.edges {
                if let Some(EdgeSource::Bisector { other, .. }) = e.source
                    && stones[other].color == stones[i].color
                {
                    add(e.start, stones[i]);
                    add(e.end, stones[i]);
                }
            }
        }
    }
    out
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

fn enumerate(p: &Position, disks: &[(Point, f64)]) -> Vec<Point> {
    let r = p.radius();
    let mut out = vec![];
    fn push4(out: &mut Vec<Point>, q: Point, a: (f64, f64), b: (f64, f64), both: bool) {
        for step in OFFSETS {
            for sa in [-1.0, 1.0] {
                for sb in if both { vec![-1.0, 1.0] } else { vec![1.0] } {
                    out.push(Point::new(
                        q.x + step * (sa * a.0 + sb * b.0),
                        q.y + step * (sa * a.1 + sb * b.1),
                    ));
                }
            }
        }
    }
    // Circle against circle: four faces meet at each crossing.
    for i in 0..disks.len() {
        for j in i + 1..disks.len() {
            for q in crossings(disks[i].0, disks[i].1, disks[j].0, disks[j].1) {
                push4(&mut out, q, unit(disks[i].0, q), unit(disks[j].0, q), true);
            }
        }
    }
    // Circle against the legal boundary: the exclusion circles and the inset.
    let exclusion: Vec<(Point, f64)> = p
        .stones()
        .iter()
        .map(|s| (Point::new(s.x, s.y), 2.0 * r))
        .collect();
    for &(c, rad) in disks {
        for &(s, e) in &exclusion {
            for q in crossings(c, rad, s, e) {
                push4(&mut out, q, unit(c, q), unit(s, q), false);
            }
        }
        for (axis, line, inward) in [
            (0, r, 1.0),
            (0, 1.0 - r, -1.0),
            (1, r, 1.0),
            (1, 1.0 - r, -1.0),
        ] {
            let (along, across) = if axis == 0 { (c.y, c.x) } else { (c.x, c.y) };
            let h2 = rad * rad - (line - across).powi(2);
            if h2 < 0.0 {
                continue;
            }
            for t in [along - h2.sqrt(), along + h2.sqrt()] {
                let q = if axis == 0 {
                    Point::new(line, t)
                } else {
                    Point::new(t, line)
                };
                let n = if axis == 0 {
                    (inward, 0.0)
                } else {
                    (0.0, inward)
                };
                push4(&mut out, q, unit(c, q), n, false);
            }
        }
    }
    // Every arc of every circle, between consecutive crossings with anything,
    // gets a point just inside and just outside its midpoint. This reaches
    // faces whose only vertices are illegal, such as the lens between two
    // circles through the same pair of stones.
    let mut boundaries: Vec<(Point, f64)> = disks.to_vec();
    boundaries.extend(exclusion.iter().copied());
    for &(c, rad) in disks {
        let mut angles: Vec<f64> = vec![];
        for &(d, e) in &boundaries {
            for q in crossings(c, rad, d, e) {
                angles.push((q.y - c.y).atan2(q.x - c.x));
            }
        }
        for (axis, line) in [(0, r), (0, 1.0 - r), (1, r), (1, 1.0 - r)] {
            let (along, across) = if axis == 0 { (c.y, c.x) } else { (c.x, c.y) };
            let h2 = rad * rad - (line - across).powi(2);
            if h2 >= 0.0 {
                for t in [along - h2.sqrt(), along + h2.sqrt()] {
                    let q = if axis == 0 {
                        Point::new(line, t)
                    } else {
                        Point::new(t, line)
                    };
                    angles.push((q.y - c.y).atan2(q.x - c.x));
                }
            }
        }
        angles.extend([0.0, 1.5, 3.0, -1.5]);
        angles.sort_by(f64::total_cmp);
        angles.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        let tau = std::f64::consts::TAU;
        for k in 0..angles.len() {
            let a = angles[k];
            let b = if k + 1 < angles.len() {
                angles[k + 1]
            } else {
                angles[0] + tau
            };
            let mid = 0.5 * (a + b);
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

fn analyse(row: &Value) -> Value {
    let p = board::position(row);
    let mover = p.to_move();
    let stones = p.stones();
    let base_geometry = voronoi_geometry(&p);
    let base = Base {
        position: &p,
        mover,
        pairs: same_colour_pairs(stones, &base_geometry.cells, stones.len()),
    };
    let legal = |q: &Point| {
        (0.0..=1.0).contains(&q.x) && (0.0..=1.0).contains(&q.y) && is_legal_placement(&p, q.x, q.y)
    };
    // Class -> (source bits, uniform hits, a representative).
    let mut classes: HashMap<Signature, (u32, u32, Point)> = HashMap::new();
    let mut record = |q: Point, bit: u32| {
        let sig = signature(&base, q);
        let entry = classes.entry(sig).or_insert((0, 0, q));
        entry.0 |= bit;
        if bit == 1 {
            entry.1 += 1;
        }
    };
    let mut state = row["seed"].as_u64().unwrap_or(1) | 1;
    let mut unit_rand = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut drawn = 0;
    let mut tries = 0;
    while drawn < UNIFORM && tries < 50 * UNIFORM {
        tries += 1;
        let q = Point::new(unit_rand(), unit_rand());
        if legal(&q) {
            record(q, 1);
            drawn += 1;
        }
    }
    let grid = FineGrid::build(&p, 128, 128, 16, |_, _| 0.0);
    let grid_points = grid.legal_placements();
    for &q in &grid_points {
        record(q, 2);
    }
    let disks = circles(&p, mover);
    let clear = |q: &Point| {
        disks
            .iter()
            .all(|(c, rad)| ((q.x - c.x).hypot(q.y - c.y) - rad).abs() > AMBIGUOUS)
    };
    let proposals: Vec<Point> = enumerate(&p, &disks)
        .into_iter()
        .filter(|q| legal(q) && clear(q))
        .collect();
    for &q in &proposals {
        record(q, 4);
    }
    for (_, d) in cut_witnesses(&p) {
        record(d.witness.unwrap(), 8);
    }
    for v in legal_set_vertices(&p) {
        if legal(&v) {
            record(v, 16);
        }
    }
    if let Ok(spec) = std::env::var("DEBUG_POINT") {
        let v: Vec<f64> = spec.split(',').map(|t| t.parse().unwrap()).collect();
        if row["game"].as_u64() == Some(v[0] as u64) {
            let q = Point::new(v[1], v[2]);
            let pattern = |q: Point| -> Vec<usize> {
                disks
                    .iter()
                    .enumerate()
                    .filter(|(_, (c, rad))| (q.x - c.x).hypot(q.y - c.y) < *rad)
                    .map(|(i, _)| i)
                    .collect()
            };
            let target = pattern(q);
            let sig = signature(&base, q);
            eprintln!("point {q:?} signature {sig:?} inside {target:?}");
            let same: Vec<_> = proposals
                .iter()
                .filter(|&&e| pattern(e) == target)
                .collect();
            eprintln!("{} proposals share the containment pattern", same.len());
            for &&e in same.iter().take(3) {
                eprintln!("  {e:?} signature {:?}", signature(&base, e));
            }
            let mut near: Vec<_> = proposals
                .iter()
                .map(|e| ((e.x - q.x).hypot(e.y - q.y), *e))
                .collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (d, e) in near.iter().take(3) {
                let pe = pattern(*e);
                let diff: Vec<_> = pe
                    .iter()
                    .filter(|i| !target.contains(i))
                    .chain(target.iter().filter(|i| !pe.contains(i)))
                    .collect();
                eprintln!(
                    "  nearest {e:?} at {d:.2e}, pattern differs in {diff:?}, signature {:?}",
                    signature(&base, *e)
                );
            }
            for i in &target {
                eprintln!("  disk {i}: {:?}", disks[*i]);
            }
        }
    }
    let list: Vec<Value> = classes
        .iter()
        .map(|((enemy, own, joins), &(bits, hits, q))| {
            json!([
                bits,
                hits,
                enemy.len(),
                own.len(),
                joins.len(),
                q.x,
                q.y,
                enemy,
                own
            ])
        })
        .collect();
    json!({
        "game": row["game"], "radius": p.radius(), "stones": stones.len(),
        "uniform": drawn, "grid": grid_points.len(), "proposals": proposals.len(),
        "circles": disks.len(), "classes": list,
    })
}

fn main() -> io::Result<()> {
    let rows: Vec<Value> = io::stdin()
        .lock()
        .lines()
        .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
        .collect();
    let next = AtomicUsize::new(0);
    let results = Mutex::new(vec![Value::Null; rows.len()]);
    let threads: usize = std::env::var("THREADS")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(8);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= rows.len() {
                        break;
                    }
                    let out = analyse(&rows[i]);
                    results.lock().unwrap()[i] = out;
                }
            });
        }
    });
    let mut out = io::BufWriter::new(io::stdout().lock());
    for r in results.into_inner().unwrap() {
        writeln!(out, "{r}")?;
    }
    out.flush()
}
