//! Experimental, root-only conditional policy. A family shares one spatial prior.
//! Compute the same invariant features here and in the replay writer.
use super::Patch;
use crate::{Action, Candidate, CandidateSource, Evaluation};
use vgo_core::{LinkKind, Point, Position, Stone, links};

pub type Weights = [f32; 16];

/// The first eight features are radial, the rest describe same-colour edges
/// immediately after insertion, before any captures. Counts on pre-existing
/// stones are differences between alternatives once the softmax is taken.
pub fn features(p: &Position, q: Point) -> Weights {
    let mut x = [0.; 16];
    let f = super::local_features(p, q);
    for (i, j) in [0, 2, 4, 9, 11, 13, 18, 21].into_iter().enumerate() {
        x[i] = f[j] as f32;
    }
    let n = p.stones().len();
    let mut stones = p.stones().to_vec();
    stones.push(Stone::new(q.x, q.y, p.to_move()));
    let after = p.with_stones_public(stones);
    for link in links(&after) {
        if link.b == n {
            x[8] += 1.;
            x[9] += f32::from(link.kind != LinkKind::Cuttable);
            x[10] += f32::from(link.kind == LinkKind::Permanent);
        } else {
            let k = if p.stones()[link.a].color == p.to_move() {
                12
            } else {
                14
            };
            x[k] += 1.;
            x[k + 1] += f32::from(link.kind != LinkKind::Cuttable);
        }
    }
    x[11] = f32::from(x[9] >= 2.);
    x
}

fn split(xs: &[Weights], w: Weights, base: f64) -> Vec<f64> {
    let mut scores: Vec<f64> = xs
        .iter()
        .map(|x| {
            x.iter()
                .zip(w)
                .map(|(&v, c)| f64::from(v) * f64::from(c))
                .sum()
        })
        .collect();
    // Bound a learned preference to 4:1 for this experiment.
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for s in &mut scores {
        *s = (*s - best).max(-4f64.ln());
    }
    let z = scores.iter().map(|s| s.exp()).sum::<f64>().ln();
    scores.iter().map(|s| base + s - z).collect()
}

type Slot = (Candidate, f64);

/// Three comparisons in a 32-slot search. Keep pass eligibility fixed.
/// Pair the first eligible region regardless of effect. For the next two
/// prefer changes to link security under small displacements.
pub(crate) fn refine(
    p: &Position,
    dims: (usize, usize),
    eval: &Evaluation,
    pool: &mut [Slot],
    logits: &mut Vec<(Point, f64)>,
    w: Weights,
    noise: &mut impl FnMut() -> f64,
) {
    let cell = |q: Point| {
        (
            (q.x * dims.0 as f64) as usize,
            (q.y * dims.1 as f64) as usize,
        )
    };
    let points: Vec<_> = pool
        .iter()
        .filter_map(|(c, _)| match c.action {
            Action::Place(q) => Some(q),
            Action::Pass => None,
        })
        .collect();
    let limit = 3.min(points.len() / 6);
    if limit > 0 {
        let mut options = Vec::new();
        for &q in points.iter().take(6) {
            if points
                .iter()
                .filter(|&&other| cell(other) == cell(q))
                .count()
                != 1
            {
                continue;
            }
            let patch = Patch::new(p, dims, q);
            let x = features(p, q);
            let mut best = None;
            for a in patch
                .proposals()
                .into_iter()
                .map(|v| v.point)
                .chain(patch.quadrants(patch.center, 0).map(|(_, a)| a))
            {
                if a == q {
                    continue;
                }
                let y = features(p, a);
                let priority = if x[9] != y[9] || x[14] != y[14] {
                    2
                } else if x[8..] != y[8..] {
                    1
                } else {
                    0
                };
                if best.is_none_or(|(_, k)| priority > k) {
                    best = Some((a, priority));
                }
                if options.is_empty() || priority == 2 {
                    break;
                }
            }
            if let Some((a, k)) = best {
                options.push((a, k));
            }
        }
        if options.len() > 1 {
            options[1..].sort_by_key(|&(_, k)| std::cmp::Reverse(k));
        }
        for (a, _) in options.into_iter().take(limit) {
            let Some(i) = pool.iter().rposition(|(c, _)| {
                matches!(c.action,Action::Place(q)
                if c.source!=CandidateSource::LegalVertex && points[6..].contains(&q)
                && points.iter().filter(|&&v|cell(v)==cell(q)).count()==1)
            }) else {
                break;
            };
            let logit = eval.policy_logit(Action::Place(a));
            pool[i] = (
                Candidate {
                    action: Action::Place(a),
                    source: CandidateSource::AreaSequence,
                },
                logit + noise(),
            );
        }
    }
    let mut done = Vec::new();
    for i in 0..pool.len() {
        let Action::Place(q) = pool[i].0.action else {
            continue;
        };
        if done.contains(&cell(q)) {
            continue;
        }
        let group: Vec<_> = pool
            .iter()
            .enumerate()
            .filter_map(|(j, (c, _))| {
                let Action::Place(a) = c.action else {
                    return None;
                };
                if cell(a) != cell(q) {
                    return None;
                }
                let logit = logits
                    .iter()
                    .find(|(v, _)| *v == a)
                    .map_or_else(|| eval.policy_logit(c.action), |x| x.1);
                Some((j, a, logit))
            })
            .collect();
        if group.len() < 2 {
            continue;
        }
        done.push(cell(q));
        let base = group.iter().map(|g| g.2).fold(f64::NEG_INFINITY, f64::max);
        let xs: Vec<_> = group.iter().map(|&(_, a, _)| features(p, a)).collect();
        for ((j, a, old), next) in group.into_iter().zip(split(&xs, w, base)) {
            pool[j].1 += next - old;
            logits.retain(|&(v, _)| v != a);
            logits.push((a, next));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conditional_conserves_mass_and_responds_to_weights() {
        let mut x = [0.; 16];
        x[9] = 1.;
        let xs = [[0.; 16], x, [0.; 16]];
        let neutral = split(&xs, [0.; 16], 2.);
        assert_eq!(neutral[0], neutral[1]);
        let learned = split(&xs, x, 2.);
        assert!(learned[1] > learned[0]);
        assert!((learned.iter().map(|s| s.exp()).sum::<f64>() - 2f64.exp()).abs() < 1e-10);
    }
}
