//! How firmly two neighbouring same-colour stones are joined.
//!
//! Two same-colour stones whose cells share an edge are in one group
//! (`spec/RULES.md`). This module asks how that edge can change, using only the
//! definitions in `spec/FORMAL.md`. Each link gets one of three exact answers:
//!
//! - [`LinkKind::Permanent`]: a stretch of the shared edge is settled. No
//!   sequence of placements can take it, so the link holds until a capture
//!   removes a stone [A20].
//! - [`LinkKind::Secure`]: no single placement takes the whole edge, but the edge
//!   has no settled stretch [A20].
//! - [`LinkKind::Cuttable`]: one legal placement takes the whole edge [A20].
//!
//! # The calculation
//!
//! Put the shared edge on the pair's bisector as `c(s) = m + s u`, `s` running
//! from `sA` to `sB`. A legal point `p` takes `c(s)`, meaning it is strictly
//! closer to `c(s)` than the pair is, on an open half-line of `s` bounded by
//! `tau(p)`: the centre of the circle through both stones and `p` [A18]. So the
//! untaken part of the edge is an interval bounded by two extremes of `tau` over
//! the legal set, one from each side of the line through the stones, and those
//! extremes are attained at legal-set vertices [A19]. The engine already
//! enumerates and indexes those vertices for placement snapping, so a link costs
//! a bounded vertex query and one pass along the segment between the stones.
//! Nothing is sampled, searched or tuned, and there is no distance cutoff.
//!
//! # Tolerance
//!
//! The geometry is computed in floating point. A stretch no longer than
//! [`COORDINATE_EPSILON`], the precision positions are compared at, counts as
//! no stretch. So a placement that leaves only a sliver that short counts as a
//! cut, and a settled stretch that short does not make a link permanent.
//!
//! Captures are not modelled: a cutting placement still counts as a cut if it
//! would itself be captured.

use std::collections::HashMap;

use crate::{
    COORDINATE_EPSILON, Color, EdgeSource, LegalSetIndex, Point, Position, Stone, numeric::length,
};

/// How firmly a link holds. Ordered from weakest to strongest.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LinkKind {
    /// One legal placement takes the whole shared edge.
    Cuttable,
    /// No single placement takes the whole edge, and none of it is settled.
    Secure,
    /// A stretch of the shared edge is settled, so no placement can ever take it.
    Permanent,
}

/// Two same-colour stones whose cells share an edge, `a < b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub a: usize,
    pub b: usize,
    pub kind: LinkKind,
}

/// Everything [`link_detail`] works out about one link, for tests and tools.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkDetail {
    pub kind: LinkKind,
    /// The bisector frame: midpoint `m` and unit normal `u`, so the edge point
    /// at parameter `s` is `m + s u`.
    pub midpoint: Point,
    pub normal: (f64, f64),
    /// The shared edge, `sA < sB`.
    pub edge: (f64, f64),
    /// The settled parameters, `[max(sA, sigma-), min(sB, sigma+)]`. Empty when
    /// the first exceeds the second, or when a legal point lies between the
    /// stones.
    pub settled: (f64, f64),
    /// A legal placement that takes the whole edge, for a cuttable link.
    pub witness: Option<Point>,
}

/// Every link in the position, ordered by `(a, b)`.
#[must_use]
pub fn links(position: &Position) -> Vec<Link> {
    let index = position.legal_index();
    shared_edges(position)
        .into_iter()
        .map(|(a, b, edge)| Link {
            a,
            b,
            kind: classify(position, index, a, b, edge).kind,
        })
        .collect()
}

/// The full working for the link between `a` and `b`, or `None` when they are
/// not same-coloured stones sharing an edge.
#[must_use]
pub fn link_detail(position: &Position, a: usize, b: usize) -> Option<LinkDetail> {
    let (a, b) = (a.min(b), a.max(b));
    shared_edges(position)
        .into_iter()
        .find(|&(x, y, _)| (x, y) == (a, b))
        .map(|(a, b, edge)| classify(position, position.legal_index(), a, b, edge))
}

/// Each cuttable link, either colour's, with its working, which includes a
/// placement that cuts it. Ordered by `(a, b)`. Tight cuts are legal-set
/// vertices [A19].
#[must_use]
pub fn cut_witnesses(position: &Position) -> Vec<(Link, LinkDetail)> {
    let index = position.legal_index();
    shared_edges(position)
        .into_iter()
        .filter_map(|(a, b, edge)| {
            let detail = classify(position, index, a, b, edge);
            detail.witness.map(|_| {
                let link = Link {
                    a,
                    b,
                    kind: detail.kind,
                };
                (link, detail)
            })
        })
        .collect()
}

/// Whether placing at `p` takes the whole shared edge of the link `detail`
/// describes, between stones `half` apart from its midpoint: `p` is strictly
/// closer than the pair to every edge point [A18]. The difference of squared
/// distances is linear along the edge, so its two ends decide.
#[must_use]
pub fn takes_edge(detail: &LinkDetail, half: f64, p: Point) -> bool {
    let (px, py) = (p.x - detail.midpoint.x, p.y - detail.midpoint.y);
    let offset = detail.normal.0 * px + detail.normal.1 * py;
    let power = px * px + py * py - half * half;
    // Up to COORDINATE_EPSILON of edge left at an end counts as taken, as it
    // does in the classification: a witness ends exactly at an edge end.
    let slack = 2.0 * offset.abs() * COORDINATE_EPSILON;
    [detail.edge.0, detail.edge.1]
        .iter()
        .all(|s| power - 2.0 * s * offset < slack)
}

/// The colour of a link, for a caller painting it.
#[must_use]
pub fn link_color(position: &Position, link: &Link) -> Color {
    position.stones()[link.a].color
}

/// The bisector frame of `a` and `b`: midpoint and the unit normal `u`, taken as
/// `b - a` turned a quarter counter-clockwise.
fn frame(a: Stone, b: Stone) -> (Point, (f64, f64), f64) {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let span = length(dx, dy);
    let midpoint = Point::new((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
    (midpoint, (-dy / span, dx / span), span / 2.0)
}

/// Each same-colour shared edge as `(a, b, (sA, sB))` with `a < b`, in `(a, b)`
/// order.
///
/// Read off the cells the position already caches, the same adjacency that
/// defines groups. A shared edge is one segment, since cells are convex [A2],
/// but both cells report it and rounding can split it; the union of everything
/// reported is taken, which is the segment.
fn shared_edges(position: &Position) -> Vec<(usize, usize, (f64, f64))> {
    let stones = position.stones();
    let mut edges: HashMap<(usize, usize), (f64, f64)> = HashMap::new();
    for (stone, cell) in position.shared_cells().iter().enumerate() {
        for edge in &cell.edges {
            let Some(EdgeSource::Bisector { other, .. }) = edge.source else {
                continue;
            };
            if other == stone || stones[stone].color != stones[other].color {
                continue;
            }
            let (a, b) = (stone.min(other), stone.max(other));
            let (midpoint, (ux, uy), _) = frame(stones[a], stones[b]);
            let along = |point: Point| ux * (point.x - midpoint.x) + uy * (point.y - midpoint.y);
            let (start, end) = (along(edge.start), along(edge.end));
            let entry = edges
                .entry((a, b))
                .or_insert((f64::INFINITY, f64::NEG_INFINITY));
            entry.0 = entry.0.min(start.min(end));
            entry.1 = entry.1.max(start.max(end));
        }
    }
    let mut edges: Vec<_> = edges
        .into_iter()
        .map(|((a, b), edge)| (a, b, edge))
        .collect();
    edges.sort_unstable_by_key(|&(a, b, _)| (a, b));
    edges
}

/// The A20 classification of one shared edge.
fn classify(
    position: &Position,
    index: &LegalSetIndex,
    a: usize,
    b: usize,
    (low, high): (f64, f64),
) -> LinkDetail {
    let stones = position.stones();
    let (first, second) = (stones[a], stones[b]);
    let (midpoint, (ux, uy), half) = frame(first, second);
    let detail = |kind, settled, witness| LinkDetail {
        kind,
        midpoint,
        normal: (ux, uy),
        edge: (low, high),
        settled,
        witness,
    };

    // A20 part 1: a legal point between the stones takes the whole edge.
    if let Some(point) = legal_point_between(position, index, first, second) {
        return detail(LinkKind::Cuttable, (1.0, 0.0), Some(point));
    }

    // sigma+ and sigma- over the legal vertices [A19]. Only a vertex inside
    // D(sB) can bring sigma+ below sB, and only one inside D(sA) can bring
    // sigma- above sA [A20], so those two disks bound the query; visiting more
    // cannot change either decision.
    let mut plus = (f64::INFINITY, None);
    let mut minus = (f64::NEG_INFINITY, None);
    let mut visit = |vertex: Point| {
        let (px, py) = (vertex.x - midpoint.x, vertex.y - midpoint.y);
        let offset = ux * px + uy * py;
        let power = px * px + py * py - half * half;
        if offset > 0.0 {
            let tau = power / (2.0 * offset);
            if tau < plus.0 {
                plus = (tau, Some(vertex));
            }
        } else if offset < 0.0 {
            let tau = power / (2.0 * offset);
            if tau > minus.0 {
                minus = (tau, Some(vertex));
            }
        }
        // offset == 0 is on the line through the stones and, with no legal point
        // between them, off the segment: it takes nothing [A18].
    };
    for s in [low, high] {
        let centre = Point::new(midpoint.x + s * ux, midpoint.y + s * uy);
        index.for_each_vertex_near(centre, length(half, s), &mut visit);
    }

    // A20 part 3, with the tolerance from the module docs: leaving no more than
    // COORDINATE_EPSILON of edge is a cut.
    if plus.0 <= low + COORDINATE_EPSILON {
        return detail(LinkKind::Cuttable, (1.0, 0.0), plus.1);
    }
    if minus.0 >= high - COORDINATE_EPSILON {
        return detail(LinkKind::Cuttable, (1.0, 0.0), minus.1);
    }
    // A20 part 2.
    let settled = (low.max(minus.0), high.min(plus.0));
    let kind = if settled.1 - settled.0 > COORDINATE_EPSILON {
        LinkKind::Permanent
    } else {
        LinkKind::Secure
    };
    detail(kind, settled, None)
}

/// A legal centre on the open segment between `a` and `b`, if there is one.
///
/// The segment stays inside the inset, which is convex and holds both stones, so
/// legality there is only separation from every stone. Each stone rules out the
/// open interval of the segment within `2r` of it, and the answer is the first
/// point no interval covers. That is the rule's own separation rather than the
/// `2r - COORDINATE_EPSILON` that `contains` accepts, so a point found here is
/// legal with the slack to spare, and a gap that exists only inside the slack
/// is not counted, as the module's tolerance says.
fn legal_point_between(
    position: &Position,
    index: &LegalSetIndex,
    a: Stone,
    b: Stone,
) -> Option<Point> {
    let minimum = 2.0 * position.radius();
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let span_squared = dx * dx + dy * dy;
    let midpoint = Point::new((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
    let mut covered: Vec<(f64, f64)> = Vec::with_capacity(8);
    let mut rule_out = |stone: Stone| {
        // |a + t d - o|^2 < minimum^2 for t strictly between the roots.
        let (ox, oy) = (a.x - stone.x, a.y - stone.y);
        let linear = dx * ox + dy * oy;
        let constant = ox * ox + oy * oy - minimum * minimum;
        let discriminant = linear * linear - span_squared * constant;
        if discriminant > 0.0 {
            let root = discriminant.sqrt();
            covered.push((
                (-linear - root) / span_squared,
                (-linear + root) / span_squared,
            ));
        }
    };
    let reach = span_squared.sqrt() / 2.0 + minimum;
    let stones = position.stones();
    if !index.for_each_stone_near(midpoint, reach, &mut |stone| rule_out(stones[stone])) {
        stones.iter().copied().for_each(&mut rule_out);
    }
    covered.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
    // `a` and `b` cover the ends of the segment themselves, so the sweep starts
    // at 0 and any gap it finds is strictly inside.
    let mut reached = 0.0_f64;
    for (start, end) in covered {
        if start >= reached && reached > 0.0 {
            break;
        }
        reached = reached.max(end);
    }
    (reached > 0.0 && reached < 1.0).then(|| Point::new(a.x + reached * dx, a.y + reached * dy))
}

/// The two-placement test that the `compact-connected` raster was trained on.
///
/// Superseded by [`links`]: it plays two greedy placements nearest the midpoint
/// rather than deciding a property of the position, and it declines pairs past
/// `2 sqrt(3) r`. It is kept only so models already trained on that raster can
/// still be evaluated, and goes when they do.
pub mod legacy {
    use crate::{Point, Position, Stone, nearest_legal_placement, numeric::length};

    const MAX_PAIR_CUT_DISTANCE: f64 = 3.464_101_615_137_754_6;
    const SAFE_PAIR_DISTANCE: f64 = 2.828_427_124_746_190_3;

    /// Same-colour pairs the two-placement test calls connected.
    #[must_use]
    pub fn connected_pairs(position: &Position) -> Vec<(usize, usize)> {
        let stones = position.stones();
        let radius = position.radius();
        let mut pairs = Vec::new();
        for a in 0..stones.len() {
            for b in (a + 1)..stones.len() {
                let (first, second) = (stones[a], stones[b]);
                if first.color != second.color {
                    continue;
                }
                let separation = length(first.x - second.x, first.y - second.y);
                if separation > MAX_PAIR_CUT_DISTANCE * radius {
                    continue;
                }
                if separation < SAFE_PAIR_DISTANCE * radius || holds(position, first, second) {
                    pairs.push((a, b));
                }
            }
        }
        pairs
    }

    fn holds(position: &Position, first: Stone, second: Stone) -> bool {
        let midpoint = Point::new((first.x + second.x) / 2.0, (first.y + second.y) / 2.0);
        let enemy = first.color.other();
        let mut probe = position.clone();
        for _ in 0..2 {
            let nearest = nearest_legal_placement(&probe, midpoint);
            if !nearest.legal {
                break;
            }
            let mut with = probe.stones().to_vec();
            with.push(Stone::new(nearest.point.x, nearest.point.y, enemy));
            probe = probe.with_stones_public(with);
        }
        probe.stones().len() == position.stones().len() || shares_a_boundary(&probe, first, second)
    }

    fn shares_a_boundary(position: &Position, a: Stone, b: Stone) -> bool {
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let span = length(dx, dy);
        if span <= 0.0 {
            return false;
        }
        let midpoint = Point::new((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
        let (ux, uy) = (-dy / span, dx / span);
        fn clip(low: &mut f64, high: &mut f64, slope: f64, bound: f64) {
            if slope.abs() < 1.0e-15 {
                if bound < 0.0 {
                    *low = 1.0;
                    *high = 0.0;
                }
            } else if slope > 0.0 {
                *high = high.min(bound / slope);
            } else {
                *low = low.max(bound / slope);
            }
        }
        let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
        clip(&mut low, &mut high, ux, 1.0 - midpoint.x);
        clip(&mut low, &mut high, -ux, midpoint.x);
        clip(&mut low, &mut high, uy, 1.0 - midpoint.y);
        clip(&mut low, &mut high, -uy, midpoint.y);
        let square = |p: f64, q: f64| p * p + q * q;
        for other in position.stones() {
            let same = (other.x - a.x).abs() < f64::EPSILON && (other.y - a.y).abs() < f64::EPSILON;
            let twin = (other.x - b.x).abs() < f64::EPSILON && (other.y - b.y).abs() < f64::EPSILON;
            if same || twin {
                continue;
            }
            let (cx, cy) = (other.x - a.x, other.y - a.y);
            let bound = square(other.x, other.y)
                - square(a.x, a.y)
                - 2.0 * (midpoint.x * cx + midpoint.y * cy);
            clip(&mut low, &mut high, 2.0 * (ux * cx + uy * cy), bound);
            if low >= high {
                return false;
            }
        }
        high - low > crate::COORDINATE_EPSILON
    }
}

#[cfg(test)]
mod tests {
    use super::{LinkKind, cut_witnesses, link_detail, links, takes_edge};
    use crate::{Color, Position, Stone};

    const R: f64 = 1.0 / 38.0;

    /// Two black stones `d` radii apart on a horizontal line `h` radii above the
    /// bottom wall, centred, and the kind of their link.
    fn pair(d: f64, h: f64) -> LinkKind {
        let position = Position::new(
            R,
            vec![
                Stone::new(0.5 - d * R / 2.0, h * R, Color::Black),
                Stone::new(0.5 + d * R / 2.0, h * R, Color::Black),
            ],
            Color::White,
        );
        let all = links(&position);
        assert_eq!(all.len(), 1, "two stones alone share one edge");
        all[0].kind
    }

    #[test]
    fn two_stones_alone_are_permanent_exactly_inside_two_root_two_radii() {
        // A20: k = 4r^2 - 2h^2 at the circles' intersection, positive below
        // 2 sqrt(2) r.
        assert_eq!(pair(2.7, 19.0), LinkKind::Permanent);
        assert_eq!(pair(2.8, 19.0), LinkKind::Permanent);
        // Past it, one stone on each side cuts; one alone takes only a half-line
        // of an edge that runs wall to wall.
        assert_eq!(pair(2.86, 19.0), LinkKind::Secure);
        assert_eq!(pair(3.9, 19.0), LinkKind::Secure);
        // From 4r a stone fits on the segment between them and takes everything.
        assert_eq!(pair(4.2, 19.0), LinkKind::Cuttable);
    }

    #[test]
    fn a_wall_can_make_a_far_pair_permanent_or_cuttable() {
        // 1.5r off the wall nothing fits between the pair and the wall, and a stone
        // above cannot reach the stretch by the wall.
        assert_eq!(pair(3.6, 1.5), LinkKind::Permanent);
        // Touching the wall, the edge ends there and one stone above takes all of it.
        assert_eq!(pair(3.6, 1.0), LinkKind::Cuttable);
    }

    #[test]
    fn a_cuttable_link_comes_with_a_placement_that_cuts_it() {
        let position = Position::new(
            R,
            vec![
                Stone::new(0.5 - 1.8 * R, R, Color::Black),
                Stone::new(0.5 + 1.8 * R, R, Color::Black),
            ],
            Color::White,
        );
        let detail = link_detail(&position, 0, 1).expect("adjacent");
        assert_eq!(detail.kind, LinkKind::Cuttable);
        let witness = detail.witness.expect("a cut has a witness");
        assert!(crate::is_legal_placement(&position, witness.x, witness.y));
        // The witness is the vertex where the edge ends, at the wall.
        assert!(takes_edge(&detail, 1.8 * R, witness));
        let mut stones = position.stones().to_vec();
        stones.push(Stone::new(witness.x, witness.y, Color::White));
        let after = position.with_stones_public(stones);
        let left = link_detail(&after, 0, 1).map_or(0.0, |detail| detail.edge.1 - detail.edge.0);
        assert!(
            left <= 2.0 * crate::COORDINATE_EPSILON,
            "{left} of edge survives"
        );
    }

    #[test]
    fn opposite_colours_and_non_neighbours_have_no_link() {
        let position = Position::new(
            R,
            vec![
                Stone::new(0.3, 0.5, Color::Black),
                Stone::new(0.3 + 2.5 * R, 0.5, Color::White),
                Stone::new(0.9, 0.5, Color::Black),
            ],
            Color::White,
        );
        assert!(
            links(&position)
                .iter()
                .all(|link| link.a != 1 && link.b != 1)
        );
        assert!(link_detail(&position, 0, 1).is_none());
    }

    /// Random legal boards, built stone by stone, from a fixed seed.
    fn random_boards(count: usize) -> Vec<Position> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unit = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..count)
            .map(|_| {
                let radius = 0.03 + 0.03 * unit();
                let mut position = Position::new(radius, vec![], Color::Black);
                for i in 0..40 {
                    let (x, y) = (unit(), unit());
                    if crate::is_legal_placement(&position, x, y) {
                        let mut stones = position.stones().to_vec();
                        let colour = if i % 2 == 0 {
                            Color::Black
                        } else {
                            Color::White
                        };
                        stones.push(Stone::new(x, y, colour));
                        position = Position::new(radius, stones, Color::Black);
                    }
                }
                position
            })
            .collect()
    }

    #[test]
    fn takes_edge_agrees_with_witnesses_and_with_placing_the_stone() {
        let mut checked = (0, 0, 0);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        for position in random_boards(60) {
            let mover = position.to_move();
            for (link, detail) in cut_witnesses(&position) {
                let (a, b) = (position.stones()[link.a], position.stones()[link.b]);
                let half = (a.x - b.x).hypot(a.y - b.y) / 2.0;
                let w = detail.witness.unwrap();
                assert!(takes_edge(&detail, half, w), "a witness takes its edge");
                checked.0 += 1;
                // Legal points near the link, some cutting it and some not.
                for _ in 0..12 {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    let t = (state >> 11) as f64 / (1u64 << 53) as f64;
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    let r = (state >> 11) as f64 / (1u64 << 53) as f64;
                    let angle = std::f64::consts::TAU * t;
                    let reach = 6.0 * position.radius() * r;
                    let (x, y) = (w.x + reach * angle.cos(), w.y + reach * angle.sin());
                    let Ok(result) = crate::place(&position, x, y) else {
                        continue;
                    };
                    if result.captured > 0 || !result.removed.is_empty() {
                        continue;
                    }
                    let after = &result.position;
                    // Stones keep their indices: the new one is appended.
                    let still = links(after).iter().any(|l| (l.a, l.b) == (link.a, link.b));
                    let p = crate::Point::new(x, y);
                    assert_eq!(
                        takes_edge(&detail, half, p),
                        !still,
                        "placing {p:?} against link {link:?} of colour {:?} (mover {mover:?})",
                        a.color
                    );
                    if still {
                        checked.1 += 1;
                    } else {
                        checked.2 += 1;
                    }
                }
            }
        }
        // Enough of both outcomes to mean something.
        assert!(
            checked.0 > 100 && checked.1 > 100 && checked.2 > 100,
            "{checked:?}"
        );
    }
}
