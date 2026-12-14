//! Exact legal vertices as Gumbel root candidates.
//!
//! A vertex of the legal set is where a stone touches two stones, or a stone
//! and a wall, or sits in an inset corner. The grid policy cannot address one:
//! each cell plays a single representative, usually its centre. This module
//! lets a fixed number of the root's considered slots go to exact vertices,
//! ranked by the policy's preference for the cells around each. Simulations
//! and the number of considered moves are unchanged.
use crate::{Action, Candidate, CandidateSource, FineGrid};
use vgo_core::{Point, Position, is_legal_placement};

/// Which exact points compete for the vertex slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VertexSource {
    /// Every legal-set vertex.
    #[default]
    All,
    /// A cutting placement for each cuttable link of either colour: an attack
    /// on the opponent's links, or the point to occupy before they cut ours.
    Cuts,
    /// The cuts the grid cannot make: no cell representative in the 3 x 3
    /// cells around the witness takes the same edge.
    Sharp,
    /// Every distinct set of the opponent's links one stone can cut that no
    /// grid placement cuts, from the arrangement of the cut disks (see
    /// [`super::arrangement`]), plus the sharp witnesses of the mover's own
    /// links, for defence. Each set is represented by its deepest point.
    CutSets,
    /// The same sets, each represented by its point closest to contact.
    CutSetsContact,
}

impl VertexSource {
    #[must_use]
    pub fn points(self, position: &Position, grid: &FineGrid) -> Vec<Point> {
        if self == Self::All {
            return position.legal_index().vertices().to_vec();
        }
        let mut points: Vec<Point> = Vec::new();
        if matches!(self, Self::CutSets | Self::CutSetsContact) {
            use super::arrangement::{Representative, uncovered_cut_sets};
            let representative = if self == Self::CutSets {
                Representative::Deep
            } else {
                Representative::Contact
            };
            points = uncovered_cut_sets(position, grid, representative);
        }
        for (link, detail) in vgo_core::cut_witnesses(position) {
            let own = position.stones()[link.a].color == position.to_move();
            if matches!(self, Self::CutSets | Self::CutSetsContact) && !own {
                continue;
            }
            let w = detail.witness.expect("a cut has a witness");
            if points.contains(&w) {
                continue;
            }
            if matches!(self, Self::Sharp | Self::CutSets | Self::CutSetsContact) {
                let (a, b) = (position.stones()[link.a], position.stones()[link.b]);
                let half = (a.x - b.x).hypot(a.y - b.y) / 2.0;
                if grid
                    .neighbour_placements(w)
                    .any(|q| vgo_core::takes_edge(&detail, half, q))
                {
                    continue;
                }
            }
            points.push(w);
        }
        points
    }
}

/// Which policy logit stands for a vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VertexRank {
    /// The highest legal logit in the 3 x 3 cells around the vertex. A vertex
    /// touches stones, so its own cell is often illegal, and training masks
    /// illegal cells out of the softmax: their logits are never trained.
    #[default]
    Near,
    /// The raw logit of the vertex's own cell, legal or not, as the
    /// discovery study ranked them.
    Own,
}

/// Swap the lowest-ranked placements among the first `wanted` entries of a
/// pool sorted by `logit + g` for up to `config.vertices` exact points from
/// `config.vertex_source`, best
/// first by their own `logit + g`. A pass keeps its place. Vertices already
/// in the considered prefix are not added twice.
///
/// Returns each added vertex with the logit that stands for it, which becomes
/// its child's policy logit. `noise` is drawn once per eligible vertex in
/// enumeration order, after every other draw, so a seeded root is unchanged
/// in everything but the swapped slots.
pub(crate) fn insert(
    position: &Position,
    grid: &FineGrid,
    pool: &mut Vec<(Candidate, f64)>,
    wanted: usize,
    config: &crate::GumbelConfig,
    noise: &mut impl FnMut() -> f64,
) -> Vec<(Point, f64)> {
    let (slots, source, rank) = (config.vertices, config.vertex_source, config.vertex_rank);
    let prefix = wanted.min(pool.len());
    let present: Vec<Point> = pool[..prefix]
        .iter()
        .filter_map(|(c, _)| match c.action {
            Action::Place(q) => Some(q),
            Action::Pass => None,
        })
        .collect();
    let mut found = Vec::new();
    for v in source.points(position, grid) {
        if present.contains(&v) || !is_legal_placement(position, v.x, v.y) {
            continue;
        }
        let (own, near) = grid.vertex_logits(v);
        let logit = match rank {
            VertexRank::Near => near,
            VertexRank::Own => own.is_finite().then_some(own),
        };
        if let Some(logit) = logit {
            found.push((v, logit, logit + noise()));
        }
    }
    // Stable, so ties keep the enumeration order.
    found.sort_by(|a, b| b.2.total_cmp(&a.2));
    let free = wanted - prefix;
    let placements = present.len();
    let added = slots.min(found.len()).min(free + placements);
    let mut remove = added.saturating_sub(free);
    let mut index = prefix;
    while remove > 0 {
        index -= 1;
        if matches!(pool[index].0.action, Action::Place(_)) {
            pool.remove(index);
            remove -= 1;
        }
    }
    let at = prefix - added.saturating_sub(free);
    let mut out = Vec::with_capacity(added);
    for (offset, &(v, logit, score)) in found[..added].iter().enumerate() {
        pool.insert(
            at + offset,
            (
                Candidate {
                    action: Action::Place(v),
                    source: CandidateSource::LegalVertex,
                },
                score,
            ),
        );
        out.push((v, logit));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use vgo_core::{Color, Stone};

    fn slots(
        vertices: usize,
        vertex_source: VertexSource,
        vertex_rank: VertexRank,
    ) -> crate::GumbelConfig {
        crate::GumbelConfig {
            vertices,
            vertex_source,
            vertex_rank,
            ..crate::GumbelConfig::play()
        }
    }

    fn grid(p: &Position) -> FineGrid {
        // Logit rises to the right, so the rightmost cells are preferred.
        FineGrid::build(p, 32, 32, 4, |_, c| c as f32 / 8.0)
    }

    fn place(q: Point) -> (Candidate, f64) {
        (
            Candidate {
                action: Action::Place(q),
                source: CandidateSource::AreaSequence,
            },
            0.0,
        )
    }

    fn pass() -> (Candidate, f64) {
        (
            Candidate {
                action: Action::Pass,
                source: CandidateSource::Pass,
            },
            0.0,
        )
    }

    #[test]
    fn vertices_replace_the_lowest_placements_and_keep_the_pass() {
        let p = Position::new(
            0.05,
            vec![
                Stone::new(0.5, 0.5, Color::Black),
                Stone::new(0.65, 0.5, Color::White),
            ],
            Color::Black,
        );
        let g = grid(&p);
        let a = Point::new(0.2, 0.2);
        let b = Point::new(0.2, 0.8);
        let c = Point::new(0.8, 0.8);
        // The pass is the last considered entry, where removal starts.
        let mut pool = vec![place(a), place(b), place(c), pass(), place(a)];
        let added = insert(
            &p,
            &g,
            &mut pool,
            4,
            &slots(2, VertexSource::All, VertexRank::Near),
            &mut || 0.0,
        );
        assert_eq!(added.len(), 2);
        let actions: Vec<_> = pool.iter().map(|(c, _)| c.action).collect();
        // a and the pass survive; b and c, the lowest placements, gave way.
        assert_eq!(actions[..2], [Action::Place(a), Action::Pass]);
        for (i, (v, logit)) in added.iter().enumerate() {
            assert_eq!(actions[2 + i], Action::Place(*v));
            assert!(is_legal_placement(&p, v.x, v.y));
            assert!(p.legal_index().vertices().contains(v));
            assert!(logit.is_finite());
            assert_eq!(pool[2 + i].0.source, CandidateSource::LegalVertex);
        }
        // Rightmost first: the logit rises with the column.
        assert!(added[0].1 >= added[1].1);
        // The tail beyond the considered prefix is untouched.
        assert_eq!(actions[4], Action::Place(a));
    }

    #[test]
    fn a_vertex_already_considered_is_not_added_twice() {
        let p = Position::new(0.05, vec![Stone::new(0.5, 0.5, Color::Black)], Color::White);
        let g = grid(&p);
        let best = {
            let mut pool = vec![pass()];
            insert(
                &p,
                &g,
                &mut pool,
                2,
                &slots(1, VertexSource::All, VertexRank::Near),
                &mut || 0.0,
            )[0]
            .0
        };
        let mut pool = vec![place(best), pass()];
        let added = insert(
            &p,
            &g,
            &mut pool,
            3,
            &slots(1, VertexSource::All, VertexRank::Near),
            &mut || 0.0,
        );
        assert_eq!(added.len(), 1);
        assert_ne!(added[0].0, best);
        // A free slot is filled without removing anything.
        assert_eq!(pool.len(), 3);
        assert_eq!(pool[0].0.action, Action::Place(best));
    }

    #[test]
    fn the_cut_source_offers_each_cuttable_links_witness() {
        // Two black stones with room for a white stone between them, and a
        // touching black pair nothing can cut.
        let p = Position::new(
            0.05,
            vec![
                Stone::new(0.4, 0.5, Color::Black),
                Stone::new(0.62, 0.5, Color::Black),
                Stone::new(0.3, 0.2, Color::Black),
                Stone::new(0.4, 0.2, Color::Black),
            ],
            Color::White,
        );
        let expected: Vec<Point> = vgo_core::links(&p)
            .iter()
            .filter(|l| l.kind == vgo_core::LinkKind::Cuttable)
            .map(|l| {
                vgo_core::link_detail(&p, l.a, l.b)
                    .unwrap()
                    .witness
                    .unwrap()
            })
            .collect();
        assert!(!expected.is_empty());
        assert_eq!(VertexSource::Cuts.points(&p, &grid(&p)), expected);
        let g = grid(&p);
        let mut pool = vec![pass()];
        let added = insert(
            &p,
            &g,
            &mut pool,
            expected.len() + 1,
            &slots(expected.len(), VertexSource::Cuts, VertexRank::Near),
            &mut || 0.0,
        );
        assert_eq!(added.len(), expected.len());
        assert!(added.iter().all(|(q, _)| expected.contains(q)));
    }
}
