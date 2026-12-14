//! Optional within-cell refinement for a dense Gumbel root.
//!
//! The policy selects the destination cell. All probes compete for its single
//! slot. They never enter the prior or the tree as independent draws.
use vgo_core::{Point, Position, nearest_legal_placement_indexed_within};
pub mod arrangement;
pub mod routing;
pub mod siblings;
pub mod vertices;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Refinement {
    #[default]
    Center,
    Snap,
    Ranked,
    Zoom,
    /// Rank local snaps, then prune a wider shortlist.
    Routed(routing::Routing),
}

/// Dimensionless radial features of the three closest stones of either colour
/// and the two nearest walls. Each scale interpolates smoothly near contact.
pub fn local_features(p: &Position, q: Point) -> [f64; 24] {
    let mut nearest = [[f64::INFINITY; 3]; 2];
    for s in p.stones() {
        let d = (s.x - q.x).powi(2) + (s.y - q.y).powi(2);
        let ns = &mut nearest[usize::from(s.color != p.to_move())];
        if d < ns[2] {
            ns[2] = d;
            if ns[2] < ns[1] {
                ns.swap(2, 1);
            }
            if ns[1] < ns[0] {
                ns.swap(1, 0);
            }
        }
    }
    let r = p.radius();
    let x = q.x.min(1. - q.x);
    let y = q.y.min(1. - q.y);
    let mut features = [0.; 24];
    for (out, gap) in features.chunks_exact_mut(3).zip(
        nearest
            .into_iter()
            .flatten()
            .map(|d| d.sqrt() / r - 2.)
            .chain([x.min(y) / r - 1., x.max(y) / r - 1.]),
    ) {
        for (v, scale) in out.iter_mut().zip([0.01, 0.15, 0.75]) {
            *v = scale / (scale + gap.max(0.));
        }
    }
    features
}

/// A continuous action and the number of neighbouring centers that snap to it.
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub point: Point,
    pub aliases: usize,
}

pub struct Patch<'a> {
    position: &'a Position,
    dims: (usize, usize),
    cell: (usize, usize),
    pub center: Point,
    pub original: Point,
}

impl<'a> Patch<'a> {
    pub fn new(position: &'a Position, dims: (usize, usize), original: Point) -> Self {
        let (w, h) = dims;
        assert!(w > 0 && h > 0);
        let cell = (
            (original.x * w as f64) as usize,
            (original.y * h as f64) as usize,
        );
        let center = Point::new(
            (cell.0 as f64 + 0.5) / w as f64,
            (cell.1 as f64 + 0.5) / h as f64,
        );
        Self {
            position,
            dims,
            cell,
            center,
            original,
        }
    }

    fn project(&self, query: Point) -> Option<Point> {
        let (w, h) = (self.dims.0 as f64, self.dims.1 as f64);
        if !(0.0..1.0).contains(&query.x) || !(0.0..1.0).contains(&query.y) {
            return None;
        }
        let dx = 1.5 / w;
        let dy = 1.5 / h;
        let snap = nearest_legal_placement_indexed_within(
            self.position,
            query,
            self.position.legal_index(),
            dx.hypot(dy),
        );
        let a = snap.point;
        (snap.legal
            && (a.x - query.x).abs() <= dx
            && (a.y - query.y).abs() <= dy
            && ((a.x * w) as usize, (a.y * h) as usize) == self.cell)
            .then_some(a)
    }

    /// The current representative is always first, including in narrow cells.
    pub fn proposals(&self) -> Vec<Probe> {
        let mut probes = Vec::with_capacity(9);
        probes.push(Probe {
            point: self.original,
            aliases: 1,
        });
        for x in -1..=1 {
            for y in -1..=1 {
                if (x, y) == (0, 0) {
                    continue;
                }
                let query = Point::new(
                    self.center.x + f64::from(x) / self.dims.0 as f64,
                    self.center.y + f64::from(y) / self.dims.1 as f64,
                );
                if let Some(a) = self.project(query) {
                    if let Some(old) = probes.iter_mut().find(|b| b.point == a) {
                        old.aliases += 1;
                    } else {
                        probes.push(Probe {
                            point: a,
                            aliases: 1,
                        });
                    }
                }
            }
        }
        probes
    }

    /// Keep the unsnapped center as the address of the next patch.
    pub fn quadrants(
        &self,
        center: Point,
        level: u32,
    ) -> impl Iterator<Item = (Point, Point)> + '_ {
        let offset = 0.25 * 0.5f64.powi(level as i32);
        [(-1., -1.), (-1., 1.), (1., -1.), (1., 1.)]
            .into_iter()
            .filter_map(move |(x, y)| {
                let q = Point::new(
                    center.x + x * offset / self.dims.0 as f64,
                    center.y + y * offset / self.dims.1 as f64,
                );
                self.project(q).map(|point| (q, point))
            })
    }
}

// Conditional ridge fit from replay. See evaluation/fit_precision.py.
const WEIGHTS: [f64; 24] = include!("precision_weights.in");

impl Patch<'_> {
    /// A single representative for this cell, with its original policy mass.
    pub fn choose(&self, mode: Refinement) -> Point {
        if mode == Refinement::Center {
            return self.original;
        }
        let probes = self.proposals();
        if mode == Refinement::Snap {
            // Prefer the most common result of a cross-cell snap. Break ties
            // by displacement to avoid depending on the order of directions.
            return probes
                .iter()
                .max_by(|a, b| {
                    a.aliases.cmp(&b.aliases).then_with(|| {
                        a.point
                            .distance(self.original)
                            .total_cmp(&b.point.distance(self.original))
                    })
                })
                .unwrap()
                .point;
        }
        self.rank(&probes, if mode == Refinement::Zoom { 3 } else { 0 })
            .0
    }

    fn ranked(&self) -> (Point, f64) {
        self.rank(&self.proposals(), 0)
    }

    fn rank(&self, probes: &[Probe], levels: u32) -> (Point, f64) {
        let value = |q| routing::radial_value(&local_features(self.position, q));
        let initial = value(self.original);
        let mut best = (self.original, initial);
        for a in &probes[1..] {
            let v = value(a.point);
            if v > best.1 {
                best = (a.point, v);
            }
        }
        let mut address = self.center;
        for level in 0..levels {
            let mut branch = None;
            let mut low = f64::INFINITY;
            for (q, point) in self.quadrants(address, level) {
                let v = value(point);
                low = low.min(v);
                if v > best.1 {
                    best = (point, v);
                }
                if branch.is_none_or(|(_, old)| v > old) {
                    branch = Some((q, v));
                }
            }
            let Some((q, high)) = branch else { break };
            // Stop where a finer split has little predicted effect. Treat the
            // score as a utility difference only within this destination cell.
            if high - low < 0.0025 {
                break;
            }
            address = q;
        }
        if best.1 - initial > 0.005 {
            (best.0, best.1 - initial)
        } else {
            (self.original, 0.)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vgo_core::Color;

    #[test]
    fn refinement_subdivides_the_original_cell_and_keeps_the_coarse_option() {
        let p = Position::new(0.05, vec![], Color::Black);
        let original = Point::new(0.5, 0.5);
        let patch = Patch::new(&p, (9, 5), original);
        assert_eq!(patch.proposals().len(), 1);
        assert_eq!(patch.choose(Refinement::Zoom), original);
        let mut center = original;
        for level in 0..3 {
            let children: Vec<_> = patch.quadrants(center, level).collect();
            assert_eq!(children.len(), 4);
            for (q, a) in &children {
                assert_eq!(q, a);
                let offset = 0.25 / (1 << level) as f64;
                assert!(((q.x - center.x).abs() * 9. - offset).abs() < 1e-14);
                assert!(((q.y - center.y).abs() * 5. - offset).abs() < 1e-14);
            }
            center = children[0].0;
        }
    }
}
