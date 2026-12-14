//! Geometry shared by replay fitting and shortlist inference.
use super::{Patch, WEIGHTS, local_features};
use crate::{Action, Candidate, Evaluation};
use vgo_core::{Point, Position};

pub const INPUTS: usize = 48;

/// Scalar projections of the local distribution of stones and walls.
/// Vectors are relative to the proposed position, in units of stone radius.
/// Their dot products preserve relative direction under rotations and reflections.
fn surroundings(p: &Position, q: Point, out: &mut [f64]) {
    let r = p.radius();
    let mut moments = [[[0.; 3]; 3]; 2];
    let mut add = |kind: usize, x: f64, y: f64, contact: f64| {
        let distance = (x * x + y * y).sqrt();
        let gap = (distance - contact).max(0.);
        for (band, scale) in moments.iter_mut().zip([0.1, 1.5]) {
            let w = (scale / (scale + gap)).powi(2);
            let v = &mut band[kind];
            v[0] += w;
            v[1] += x / distance * w;
            v[2] += y / distance * w;
        }
    };
    for s in p.stones() {
        add(
            usize::from(s.color != p.to_move()),
            (s.x - q.x) / r,
            (s.y - q.y) / r,
            2.,
        );
    }
    add(2, -q.x / r, 0., 1.);
    add(2, (1. - q.x) / r, 0., 1.);
    add(2, 0., -q.y / r, 1.);
    add(2, 0., (1. - q.y) / r, 1.);
    for (dst, m) in out.chunks_exact_mut(9).zip(moments) {
        let mut k = 3;
        for (i, a) in m.iter().enumerate() {
            dst[i] = a[0];
            for b in &m[..=i] {
                dst[k] = a[1] * b[1] + a[2] * b[2];
                k += 1;
            }
        }
    }
}

pub(super) fn radial_value(x: &[f64]) -> f64 {
    x.iter().zip(WEIGHTS).map(|(x, w)| x * w).sum()
}

/// Last six channels supply board context, the net's preference for the cell
/// and displacement from the original representative.
pub fn features(
    p: &Position,
    q: Point,
    base: Point,
    relative_logit: f64,
    log_prior: f64,
) -> [f64; INPUTS] {
    let mut x = [0.; INPUTS];
    x[..24].copy_from_slice(&local_features(p, q));
    surroundings(p, q, &mut x[24..42]);
    x[42] = 1. / (32. * p.radius());
    x[43] = p.stones().len() as f64 * p.radius().powi(2);
    x[44] = relative_logit;
    x[45] = log_prior;
    x[46] = q.distance(base) / p.radius();
    if q != base {
        x[47] = radial_value(&x[..24]) - radial_value(&local_features(p, base));
    }
    x
}

/// Shortlist pruning is independent of the final Gumbel scores and priors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Routing {
    /// The number of placements to inspect before keeping the search width.
    Gain(usize),
    Mean,
    Upside,
}

type Weights = [[f64; INPUTS + 2]; 32];
static MEAN: Weights = include!("network.in");
static UPSIDE: Weights = include!("upside.in");

fn predict(x: &[f64; INPUTS], weights: &Weights) -> f64 {
    weights
        .iter()
        .map(|w| {
            let hidden = w[INPUTS] + x.iter().zip(w).map(|(a, b)| a * b).sum::<f64>();
            hidden.max(0.) * w[INPUTS + 1]
        })
        .sum()
}

/// The input is in decreasing policy + noise order, including pass. Keep
/// pass eligible iff it was originally eligible, even when dropping stronger
/// placements would otherwise move it above the cutoff.
pub(crate) fn prune(
    p: &Position,
    dims: (usize, usize),
    eval: &Evaluation,
    pool: &mut Vec<(Candidate, f64)>,
    wanted: usize,
    mode: Routing,
) {
    let pass = pool
        .iter()
        .position(|(c, _)| c.action == Action::Pass)
        .unwrap();
    let held = (pass >= wanted).then(|| pool.remove(pass));
    let count = wanted - usize::from(pass < wanted);
    let keep = count.div_ceil(2);
    let logits: Vec<_> = if matches!(mode, Routing::Gain(_)) {
        Vec::new()
    } else {
        pool.iter()
            .filter(|(c, _)| c.action != Action::Pass)
            .map(|(c, _)| eval.policy_logit(c.action))
            .collect()
    };
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let normalizer = logits.iter().map(|l| (l - max).exp()).sum::<f64>().ln();
    let mut scores = Vec::new();
    let mut retain = vec![true; pool.len()];
    // Closed grid cells can snap to an identical point on their shared
    // edge. Keep the first occurrence and spend the saved slot elsewhere.
    let mut seen = std::collections::HashSet::with_capacity(pool.len());
    let mut rank = 0;
    for (i, (c, _)) in pool.iter_mut().enumerate() {
        let Action::Place(base) = c.action else {
            continue;
        };
        let patch = Patch::new(p, dims, base);
        let (q, gain) = patch.ranked();
        c.action = Action::Place(q);
        let slot = rank;
        rank += 1;
        if !seen.insert((q.x.to_bits(), q.y.to_bits())) {
            retain[i] = false;
            continue;
        }
        if seen.len() > keep {
            let score = match mode {
                Routing::Gain(_) => gain,
                Routing::Mean | Routing::Upside => {
                    let relative = logits[slot] - max;
                    let x = features(p, q, base, relative, relative - normalizer);
                    predict(
                        &x,
                        if mode == Routing::Mean {
                            &MEAN
                        } else {
                            &UPSIDE
                        },
                    )
                }
            };
            scores.push((i, score));
        }
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    for &(i, _) in scores.iter().skip(count - keep) {
        retain[i] = false;
    }
    let mut mask = retain.into_iter();
    pool.retain(|_| mask.next().unwrap());
    if let Some(pass) = held {
        pool.push(pass);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CandidateSource, Evaluator, NaiveEvaluator};
    use vgo_core::{Color, Stone};

    #[test]
    fn routing_skips_an_exact_alias_and_retains_the_pass_slot() {
        let p = Position::new(0.05, vec![], Color::Black);
        let ev = NaiveEvaluator.evaluate(&p).unwrap();
        let a = Point::new(0.25, 0.5);
        let b = Point::new(0.5, 0.5);
        let c = Point::new(0.75, 0.5);
        let place = |q| Candidate {
            source: CandidateSource::AreaSequence,
            action: Action::Place(q),
        };
        let pass = Candidate {
            source: CandidateSource::Pass,
            action: Action::Pass,
        };
        for (pass_at, expected) in [
            (1, vec![Action::Place(a), Action::Pass, Action::Place(b)]),
            (
                3,
                vec![
                    Action::Place(a),
                    Action::Place(b),
                    Action::Place(c),
                    Action::Pass,
                ],
            ),
        ] {
            let mut pool = vec![place(a), place(a), place(b), place(c)];
            pool.insert(pass_at, pass);
            let mut pool = pool
                .into_iter()
                .enumerate()
                .map(|(i, c)| (c, -(i as f64)))
                .collect();
            prune(&p, (128, 128), &ev, &mut pool, 3, Routing::Gain(4));
            assert_eq!(
                pool.iter().map(|(c, _)| c.action).collect::<Vec<_>>(),
                expected
            );
            assert_eq!(pool[0].1, 0.);
        }
    }

    #[test]
    fn routing_features_follow_board_symmetries_and_colour_swap() {
        let p = Position::new(
            0.05,
            vec![
                Stone::new(0.3, 0.25, Color::White),
                Stone::new(0.26, 0.42, Color::Black),
            ],
            Color::Black,
        );
        let x = features(
            &p,
            Point::new(0.15, 0.32),
            Point::new(0.152, 0.321),
            -0.2,
            -2.,
        );
        for flip in [false, true] {
            let transform = |a: f64, b: f64| Point::new(if flip { 1. - b } else { b }, a);
            let stones = p
                .stones()
                .iter()
                .map(|s| {
                    let t = transform(s.x, s.y);
                    Stone::new(
                        t.x,
                        t.y,
                        if s.color == Color::Black {
                            Color::White
                        } else {
                            Color::Black
                        },
                    )
                })
                .collect();
            let mirror = Position::new(p.radius(), stones, Color::White);
            let y = features(
                &mirror,
                transform(0.15, 0.32),
                transform(0.152, 0.321),
                -0.2,
                -2.,
            );
            assert!(x.iter().zip(y).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }
}
