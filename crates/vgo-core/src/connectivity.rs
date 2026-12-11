//! Which same-colour pairs an enemy cannot wedge apart.
//!
//! Two stones of one colour are **connected** when no enemy placement can
//! separate their cells into different groups. It is not a rule -- nothing here
//! changes what is legal or what is captured -- but it is the fact a player is
//! actually reading when they look at a shape, and it is hard to see from a
//! Voronoi diagram alone. `voronoigo.com` draws it as a line between the two
//! stones.
//!
//! # Three answers, and why the third is not a verdict
//!
//! [`CutKind::TooFar`] means the question was declined, not answered either way.
//! Past [`MAX_PAIR_CUT_DISTANCE`] an enemy stone fits *between* the two ends and
//! the two-placement search below stops being trustworthy: the best first
//! placement can crowd its partner out of a spot it would have had, so the
//! search can report a connection that is not there. A false "connected" is the
//! one answer this must not give, so it declines instead.
//!
//! # The search
//!
//! An enemy needs two placements to cut, one on each side of the line, so the
//! test plays the two best ones and asks whether the pair came apart:
//!
//! 1. Below [`SAFE_PAIR_DISTANCE`] there is no room for a cutting stone at all,
//!    and the answer is [`Connected`](CutKind::Connected) without any geometry.
//!    This is deliberately optimistic -- it assumes a cutter respects the dead
//!    zone, which a forced eye can break -- because paying for the full test on
//!    every close pair costs more than the cases it would catch.
//! 2. Otherwise place an enemy stone at the legal point nearest the midpoint,
//!    then a second at the legal point nearest the midpoint *given the first*,
//!    and ask whether `a` and `b` still share a group.
//!
//! This is a reimplementation of the idea, not a port. The reference is
//! `csun/voronoi-go-rs`, which is AGPL; a model input has to be computable
//! wherever the model runs, including a browser bundle, so linking it is not
//! available to us. Its constants are documented as experimental rather than
//! derived, so ours will not agree with it everywhere. That is acceptable here
//! in a way it would not be for a rule: this channel informs the network, and a
//! disagreement costs accuracy rather than legality.

use crate::{Color, Point, Position, Stone, nearest_legal_placement, numeric::length};

/// Furthest apart a pair may be for the question to be answered at all.
///
/// `2*sqrt(3)` stone radii, and derived rather than tuned: a cutting stone keeps
/// a diameter from both ends, so the nearest it can come to the line between
/// them is `sqrt(4 - (d/2)^2)` radii, which falls to one radius exactly at
/// `d = 2*sqrt(3)`. Past that an enemy fits between the ends.
pub const MAX_PAIR_CUT_DISTANCE: f64 = 3.464_101_615_137_754_6;

/// Below this separation a pair is uncuttable outright: the dead zone leaves no
/// room for a stone that could wedge between them.
///
/// `2*sqrt(2)` stone radii. Experimental in the reference, and kept here for the
/// same reason -- it is where the cheap answer stops being safe, not a
/// consequence of anything above it.
pub const SAFE_PAIR_DISTANCE: f64 = 2.828_427_124_746_190_3;

/// What the geometry says about the line between two same-colour stones.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CutKind {
    /// No enemy pair separates them.
    Connected,
    /// An enemy pair does. A cut target.
    Cuttable,
    /// Further apart than [`MAX_PAIR_CUT_DISTANCE`], so nothing was computed.
    /// Not a verdict in either direction.
    TooFar,
}

/// Whether an enemy can wedge `a` and `b` apart, by stone index.
///
/// Returns `None` when the question is malformed rather than unanswerable: the
/// same stone twice, or two colours. Those are caller errors, and folding them
/// into [`CutKind`] is what would let one be acted on by mistake.
#[must_use]
pub fn pair_cut(position: &Position, a: usize, b: usize) -> Option<CutKind> {
    let stones = position.stones();
    if a == b || a >= stones.len() || b >= stones.len() {
        return None;
    }
    let (first, second) = (stones[a], stones[b]);
    if first.color != second.color {
        return None;
    }
    let radius = position.radius();
    let separation = length(first.x - second.x, first.y - second.y);
    if separation > MAX_PAIR_CUT_DISTANCE * radius {
        return Some(CutKind::TooFar);
    }
    if separation < SAFE_PAIR_DISTANCE * radius {
        return Some(CutKind::Connected);
    }

    let midpoint = Point::new((first.x + second.x) / 2.0, (first.y + second.y) / 2.0);
    let enemy = first.color.other();
    let mut probe = position.clone();
    // Two placements, the second aware of the first. If either has nowhere to
    // go, the enemy cannot mount the cut.
    for _ in 0..2 {
        let nearest = nearest_legal_placement(&probe, midpoint);
        if !nearest.legal {
            break;
        }
        let mut with = probe.stones().to_vec();
        with.push(Stone::new(nearest.point.x, nearest.point.y, enemy));
        probe = probe.with_stones_public(with);
    }
    if probe.stones().len() == stones.len() {
        return Some(CutKind::Connected);
    }

    // Did the pair come apart? Two Voronoi cells belong to one group only if
    // they are adjacent somewhere, so this asks whether the bisector between
    // them still owns any board -- which is a local question about half-planes,
    // not a reason to rebuild the diagram.
    if shares_a_boundary(&probe, first, second) {
        Some(CutKind::Connected)
    } else {
        Some(CutKind::Cuttable)
    }
}

/// Whether `a` and `b` own a positive-length stretch of their common bisector.
///
/// That is exactly Voronoi adjacency, and it costs one pass over the stones
/// rather than a diagram. Walk the bisector as `m + t*u`; every other stone
/// clips `t` to a half-line, since `|x-a| <= |x-c|` is linear in `t`, and the
/// board clips it to a box. If what survives has length, the two cells touch.
///
/// Rebuilding the diagram instead measured 0.45 ms per position at 28 stones and
/// 5.9 ms at 52 -- more than the whole raster, and eight times it, for one
/// channel.
fn shares_a_boundary(position: &Position, a: Stone, b: Stone) -> bool {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let span = length(dx, dy);
    if span <= 0.0 {
        return false;
    }
    let midpoint = Point::new((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
    // Unit vector along the bisector, perpendicular to a->b.
    let (ux, uy) = (-dy / span, dx / span);

    // slope * t <= bound, applied to the running interval. A free function
    // rather than a closure so the loop below can still read the interval to
    // bail early.
    fn clip(low: &mut f64, high: &mut f64, slope: f64, bound: f64) {
        if slope.abs() < 1.0e-15 {
            // No dependence on t: either every t satisfies it, or none does.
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

    // The board, so an unbounded bisector does not count as shared edge off it.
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
        // |x-a|^2 <= |x-other|^2  =>  2 x.(other-a) <= |other|^2 - |a|^2
        let (cx, cy) = (other.x - a.x, other.y - a.y);
        let bound =
            square(other.x, other.y) - square(a.x, a.y) - 2.0 * (midpoint.x * cx + midpoint.y * cy);
        clip(&mut low, &mut high, 2.0 * (ux * cx + uy * cy), bound);
        if low >= high {
            return false;
        }
    }
    high - low > crate::COORDINATE_EPSILON
}

/// Every same-colour pair/// Every same-colour pair the geometry says cannot be separated.
///
/// Only pairs within [`MAX_PAIR_CUT_DISTANCE`] are considered, which is what
/// keeps this near-linear rather than quadratic in a real position: a stone has
/// a bounded number of neighbours that close.
#[must_use]
pub fn connected_pairs(position: &Position) -> Vec<(usize, usize)> {
    let stones = position.stones();
    let reach = MAX_PAIR_CUT_DISTANCE * position.radius();
    let mut pairs = Vec::new();
    for a in 0..stones.len() {
        for b in (a + 1)..stones.len() {
            if stones[a].color != stones[b].color {
                continue;
            }
            if length(stones[a].x - stones[b].x, stones[a].y - stones[b].y) > reach {
                continue;
            }
            if pair_cut(position, a, b) == Some(CutKind::Connected) {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// The pair-by-pair algorithm [`connected_pairs`] must agree with exactly: every
/// same-colour pair within reach, each through [`pair_cut`] on the whole board.
///
/// Kept as the definition of the answer, for tests and benchmarks to compare a
/// faster form against. Not for use in a hot path.
#[doc(hidden)]
#[must_use]
pub fn connected_pairs_reference(position: &Position) -> Vec<(usize, usize)> {
    let stones = position.stones();
    let reach = MAX_PAIR_CUT_DISTANCE * position.radius();
    let mut pairs = Vec::new();
    for a in 0..stones.len() {
        for b in (a + 1)..stones.len() {
            if stones[a].color != stones[b].color {
                continue;
            }
            if length(stones[a].x - stones[b].x, stones[a].y - stones[b].y) > reach {
                continue;
            }
            if pair_cut(position, a, b) == Some(CutKind::Connected) {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// Experiment: [`connected_pairs`] with both placements answered from a legal
/// index -- the position's own for the first, extended by that one stone for
/// the second -- instead of enumerating the board's vertices per call.
#[doc(hidden)]
#[must_use]
pub fn connected_pairs_indexed(position: &Position) -> Vec<(usize, usize)> {
    let stones = position.stones();
    let radius = position.radius();
    let reach = MAX_PAIR_CUT_DISTANCE * radius;
    let base = position.legal_index();
    let mut pairs = Vec::new();
    for a in 0..stones.len() {
        for b in (a + 1)..stones.len() {
            let (first, second) = (stones[a], stones[b]);
            if first.color != second.color {
                continue;
            }
            let separation = length(first.x - second.x, first.y - second.y);
            if separation > reach {
                continue;
            }
            if separation < SAFE_PAIR_DISTANCE * radius {
                pairs.push((a, b));
                continue;
            }
            let midpoint = Point::new((first.x + second.x) / 2.0, (first.y + second.y) / 2.0);
            let enemy = first.color.other();
            let one = crate::nearest_legal_placement_indexed(position, midpoint, base);
            if !one.legal {
                pairs.push((a, b));
                continue;
            }
            let mut with = stones.to_vec();
            with.push(Stone::new(one.point.x, one.point.y, enemy));
            let mut probe = position.with_stones(with);
            probe.link_parent_index(std::sync::Arc::clone(base));
            let two = crate::nearest_legal_placement_indexed(&probe, midpoint, probe.legal_index());
            if two.legal {
                let mut with = probe.stones().to_vec();
                with.push(Stone::new(two.point.x, two.point.y, enemy));
                probe = probe.with_stones(with);
            }
            if shares_a_boundary(&probe, first, second) {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// Experiment: [`connected_pairs`] placing both cutting stones against only the
/// stones within `window` radii of the midpoint, falling back to the indexed
/// form when a placement lands too far out for that to be exact.
///
/// The local legal set contains the board's, so a local answer that is legal on
/// the board is the board's answer. It is, when it lands within `window - 2`
/// radii: every stone close enough to make it illegal was in the window.
#[doc(hidden)]
#[must_use]
pub fn connected_pairs_local(position: &Position, window: f64) -> Vec<(usize, usize)> {
    let stones = position.stones();
    let radius = position.radius();
    let reach = MAX_PAIR_CUT_DISTANCE * radius;
    let gather = window * radius;
    let trusted = (window - 2.0) * radius;
    let mut base = None;
    let mut pairs = Vec::new();
    let mut local: Vec<Stone> = Vec::with_capacity(64);
    for a in 0..stones.len() {
        for b in (a + 1)..stones.len() {
            let (first, second) = (stones[a], stones[b]);
            if first.color != second.color {
                continue;
            }
            let separation = length(first.x - second.x, first.y - second.y);
            if separation > reach {
                continue;
            }
            if separation < SAFE_PAIR_DISTANCE * radius {
                pairs.push((a, b));
                continue;
            }
            let midpoint = Point::new((first.x + second.x) / 2.0, (first.y + second.y) / 2.0);
            let enemy = first.color.other();
            local.clear();
            local.extend(
                stones
                    .iter()
                    .copied()
                    .filter(|stone| length(stone.x - midpoint.x, stone.y - midpoint.y) <= gather),
            );
            let mut cuts: Vec<Stone> = Vec::with_capacity(2);
            let mut exact = true;
            for _ in 0..2 {
                let probe = position.with_stones(local.clone());
                let nearest = crate::nearest_legal_placement(&probe, midpoint);
                if !nearest.legal
                    || length(nearest.point.x - midpoint.x, nearest.point.y - midpoint.y) > trusted
                {
                    exact = false;
                    break;
                }
                let cut = Stone::new(nearest.point.x, nearest.point.y, enemy);
                local.push(cut);
                cuts.push(cut);
            }
            let connected = if exact {
                let mut with = stones.to_vec();
                with.extend_from_slice(&cuts);
                shares_a_boundary(&position.with_stones(with), first, second)
            } else {
                let base =
                    base.get_or_insert_with(|| std::sync::Arc::clone(position.legal_index()));
                pair_connected_indexed(position, base, a, b)
            };
            if connected {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

fn pair_connected_indexed(
    position: &Position,
    base: &std::sync::Arc<crate::LegalSetIndex>,
    a: usize,
    b: usize,
) -> bool {
    let stones = position.stones();
    let (first, second) = (stones[a], stones[b]);
    let midpoint = Point::new((first.x + second.x) / 2.0, (first.y + second.y) / 2.0);
    let enemy = first.color.other();
    let one = crate::nearest_legal_placement_indexed(position, midpoint, base);
    if !one.legal {
        return true;
    }
    let mut with = stones.to_vec();
    with.push(Stone::new(one.point.x, one.point.y, enemy));
    let mut probe = position.with_stones(with);
    probe.link_parent_index(std::sync::Arc::clone(base));
    let two = crate::nearest_legal_placement_indexed(&probe, midpoint, probe.legal_index());
    if two.legal {
        let mut with = probe.stones().to_vec();
        with.push(Stone::new(two.point.x, two.point.y, enemy));
        probe = probe.with_stones(with);
    }
    shares_a_boundary(&probe, first, second)
}

/// TEMPORARY: stage timings of the indexed form, in seconds: base index, first
/// placements, probe and extended index, second placements, boundary tests.
#[doc(hidden)]
#[must_use]
pub fn indexed_stage_times(position: &Position) -> [f64; 5] {
    use std::time::Instant;
    let mut t = [0.0; 5];
    let stones = position.stones();
    let radius = position.radius();
    let clock = Instant::now();
    let base = std::sync::Arc::clone(position.legal_index());
    t[0] += clock.elapsed().as_secs_f64();
    for a in 0..stones.len() {
        for b in (a + 1)..stones.len() {
            let (first, second) = (stones[a], stones[b]);
            if first.color != second.color {
                continue;
            }
            let separation = length(first.x - second.x, first.y - second.y);
            if separation > MAX_PAIR_CUT_DISTANCE * radius
                || separation < SAFE_PAIR_DISTANCE * radius
            {
                continue;
            }
            let midpoint = Point::new((first.x + second.x) / 2.0, (first.y + second.y) / 2.0);
            let enemy = first.color.other();
            let clock = Instant::now();
            let one = crate::nearest_legal_placement_indexed(position, midpoint, &base);
            t[1] += clock.elapsed().as_secs_f64();
            if !one.legal {
                continue;
            }
            let clock = Instant::now();
            let mut with = stones.to_vec();
            with.push(Stone::new(one.point.x, one.point.y, enemy));
            let mut probe = position.with_stones(with);
            probe.link_parent_index(std::sync::Arc::clone(&base));
            let index = std::sync::Arc::clone(probe.legal_index());
            t[2] += clock.elapsed().as_secs_f64();
            let clock = Instant::now();
            let two = crate::nearest_legal_placement_indexed(&probe, midpoint, &index);
            t[3] += clock.elapsed().as_secs_f64();
            let clock = Instant::now();
            if two.legal {
                let mut with = probe.stones().to_vec();
                with.push(Stone::new(two.point.x, two.point.y, enemy));
                probe = probe.with_stones(with);
            }
            std::hint::black_box(shares_a_boundary(&probe, first, second));
            t[4] += clock.elapsed().as_secs_f64();
        }
    }
    t
}

/// Experiment: [`connected_pairs_indexed`] with each placement searched only
/// within `window` radii of the midpoint first, the full search only when
/// nothing legal is that close, and the boundary test run without copying.
#[doc(hidden)]
#[must_use]
pub fn connected_pairs_within(position: &Position, window: f64) -> Vec<(usize, usize)> {
    let stones = position.stones();
    let radius = position.radius();
    let reach = MAX_PAIR_CUT_DISTANCE * radius;
    let near = window * radius;
    let base = position.legal_index();
    let nearest = |probe: &Position, index: &crate::LegalSetIndex, point: Point| {
        let bounded = crate::nearest_legal_placement_indexed_within(probe, point, index, near);
        if bounded.legal && length(bounded.point.x - point.x, bounded.point.y - point.y) <= near {
            bounded
        } else {
            crate::nearest_legal_placement_indexed(probe, point, index)
        }
    };
    let mut pairs = Vec::new();
    for a in 0..stones.len() {
        for b in (a + 1)..stones.len() {
            let (first, second) = (stones[a], stones[b]);
            if first.color != second.color {
                continue;
            }
            let separation = length(first.x - second.x, first.y - second.y);
            if separation > reach {
                continue;
            }
            if separation < SAFE_PAIR_DISTANCE * radius {
                pairs.push((a, b));
                continue;
            }
            let midpoint = Point::new((first.x + second.x) / 2.0, (first.y + second.y) / 2.0);
            let enemy = first.color.other();
            let one = nearest(position, base, midpoint);
            if !one.legal {
                pairs.push((a, b));
                continue;
            }
            let cut = Stone::new(one.point.x, one.point.y, enemy);
            let mut with = stones.to_vec();
            with.push(cut);
            let mut probe = position.with_stones(with);
            probe.link_parent_index(std::sync::Arc::clone(base));
            let two = nearest(&probe, probe.legal_index(), midpoint);
            let cuts = if two.legal {
                vec![cut, Stone::new(two.point.x, two.point.y, enemy)]
            } else {
                vec![cut]
            };
            if shares_a_boundary_among(stones, &cuts, first, second) {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// [`shares_a_boundary`] over `stones` and `extra`, without building a position.
fn shares_a_boundary_among(stones: &[Stone], extra: &[Stone], a: Stone, b: Stone) -> bool {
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
    for other in stones.iter().chain(extra) {
        let same = (other.x - a.x).abs() < f64::EPSILON && (other.y - a.y).abs() < f64::EPSILON;
        let twin = (other.x - b.x).abs() < f64::EPSILON && (other.y - b.y).abs() < f64::EPSILON;
        if same || twin {
            continue;
        }
        let (cx, cy) = (other.x - a.x, other.y - a.y);
        let bound =
            square(other.x, other.y) - square(a.x, a.y) - 2.0 * (midpoint.x * cx + midpoint.y * cy);
        clip(&mut low, &mut high, 2.0 * (ux * cx + uy * cy), bound);
        if low >= high {
            return false;
        }
    }
    high - low > crate::COORDINATE_EPSILON
}

/// The stretch of `a` and `b`'s bisector they own among `stones` and `extra`,
/// as its midpoint-relative ends along the bisector's unit vector `u`, or `None`
/// when it has no length.
fn shared_interval(
    stones: &[Stone],
    extra: &[Stone],
    a: Stone,
    b: Stone,
) -> Option<(f64, f64, (f64, f64))> {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let span = length(dx, dy);
    if span <= 0.0 {
        return None;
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
    for other in stones.iter().chain(extra) {
        let same = (other.x - a.x).abs() < f64::EPSILON && (other.y - a.y).abs() < f64::EPSILON;
        let twin = (other.x - b.x).abs() < f64::EPSILON && (other.y - b.y).abs() < f64::EPSILON;
        if same || twin {
            continue;
        }
        let (cx, cy) = (other.x - a.x, other.y - a.y);
        let bound =
            square(other.x, other.y) - square(a.x, a.y) - 2.0 * (midpoint.x * cx + midpoint.y * cy);
        clip(&mut low, &mut high, 2.0 * (ux * cx + uy * cy), bound);
        if low >= high {
            return None;
        }
    }
    (high - low > crate::COORDINATE_EPSILON).then_some((low, high, (ux, uy)))
}

/// Experiment: [`connected_pairs_within`], skipping a placement that lands too
/// far from the pair to clip the bisector stretch they share.
///
/// A stone at `p` takes the point `x` of that stretch only if `|x-p| < |x-a|`,
/// so a stone further than `max |x-m| + max |x-a|` from the midpoint `m` takes
/// none of it. The second placement lands no nearer than the first, since one
/// more stone only shrinks the legal set; so when nothing legal is that close,
/// neither placement can cut, and when only the second is too far, the first
/// alone decides.
#[doc(hidden)]
#[must_use]
pub fn connected_pairs_reach(position: &Position) -> Vec<(usize, usize)> {
    connected_pairs_reach_counted(position, &mut [0; 4])
}

/// TEMPORARY: [`connected_pairs_reach`], counting the in-band pairs settled as
/// not adjacent, with nothing legal in reach, by one placement, and by two.
const SHORT_CIRCUIT_AFTER_FIRST: bool = true;

#[doc(hidden)]
pub fn connected_pairs_reach_counted(
    position: &Position,
    counts: &mut [usize; 4],
) -> Vec<(usize, usize)> {
    let stones = position.stones();
    let radius = position.radius();
    let reach = MAX_PAIR_CUT_DISTANCE * radius;
    let base = position.legal_index();
    let mut anywhere: Option<bool> = None;
    let nearest = |probe: &Position, index: &crate::LegalSetIndex, point: Point, near: f64| {
        let bounded = crate::nearest_legal_placement_indexed_within(probe, point, index, near);
        if bounded.legal && length(bounded.point.x - point.x, bounded.point.y - point.y) <= near {
            bounded
        } else {
            crate::nearest_legal_placement_indexed(probe, point, index)
        }
    };
    let mut pairs = Vec::new();
    for a in 0..stones.len() {
        for b in (a + 1)..stones.len() {
            let (first, second) = (stones[a], stones[b]);
            if first.color != second.color {
                continue;
            }
            let separation = length(first.x - second.x, first.y - second.y);
            if separation > reach {
                continue;
            }
            if separation < SAFE_PAIR_DISTANCE * radius {
                pairs.push((a, b));
                continue;
            }
            let midpoint = Point::new((first.x + second.x) / 2.0, (first.y + second.y) / 2.0);
            let Some((low, high, (ux, uy))) = shared_interval(stones, &[], first, second) else {
                // Not adjacent now, so any cut stands -- unless there is nowhere
                // at all to put one, which the reference calls connected.
                counts[0] += 1;
                let any = *anywhere.get_or_insert_with(|| {
                    crate::nearest_legal_placement_indexed(position, midpoint, base).legal
                });
                if !any {
                    pairs.push((a, b));
                }
                continue;
            };
            let end = |t: f64| length(midpoint.x + t * ux - first.x, midpoint.y + t * uy - first.y);
            let threat = low.abs().max(high.abs()) + end(low).max(end(high));
            let threat = threat * (1.0 + 1.0e-9) + 1.0e-12;
            if crate::no_legal_point_closer_than_indexed(position, midpoint, threat, base) {
                counts[1] += 1;
                pairs.push((a, b));
                continue;
            }
            let enemy = first.color.other();
            let one = nearest(position, base, midpoint, threat);
            let cut = Stone::new(one.point.x, one.point.y, enemy);
            // One stone already took the whole stretch: a second only shrinks it.
            if SHORT_CIRCUIT_AFTER_FIRST && shared_interval(stones, &[cut], first, second).is_none()
            {
                counts[2] += 1;
                continue;
            }
            let mut with = stones.to_vec();
            with.push(cut);
            let mut probe = position.with_stones(with);
            probe.link_parent_index(std::sync::Arc::clone(base));
            let index = probe.legal_index();
            let cuts = if crate::no_legal_point_closer_than_indexed(&probe, midpoint, threat, index)
            {
                counts[2] += 1;
                vec![cut]
            } else {
                counts[3] += 1;
                let two = nearest(&probe, index, midpoint, threat);
                vec![cut, Stone::new(two.point.x, two.point.y, enemy)]
            };
            if shared_interval(stones, &cuts, first, second).is_some() {
                pairs.push((a, b));
            }
        }
    }
    pairs
}

/// The colour of a connected pair, for a caller painting them.
#[must_use]
pub fn pair_color(position: &Position, pair: (usize, usize)) -> Color {
    position.stones()[pair.0].color
}
