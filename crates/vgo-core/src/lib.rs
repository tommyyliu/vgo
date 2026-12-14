#![forbid(unsafe_code)]

mod analysis;
mod connectivity;
mod game;
mod legal_set;
mod model;
mod numeric;
mod stone_run;
mod voronoi;

pub use analysis::{Analysis, Outcome, Score, Settlement};
pub use connectivity::{
    Link, LinkDetail, LinkKind, cut_witnesses, legacy as legacy_connectivity, link_color,
    link_detail, links, takes_edge,
};
pub use game::{GameEvent, MoveError, MoveResult, pass, place};
pub use legal_set::{
    LegalSetIndex, Nearest, contains as is_legal_placement, distance as distance_to_legal_set,
    in_inset as is_inside_legal_inset, nearest as nearest_legal_placement,
    nearest_indexed as nearest_legal_placement_indexed,
    nearest_indexed_within as nearest_legal_placement_indexed_within,
    nearest_with as nearest_legal_placement_with, none_closer_than as no_legal_point_closer_than,
    none_closer_than_except_vertices,
    none_closer_than_indexed as no_legal_point_closer_than_indexed, vertices as legal_set_vertices,
};
pub use model::{Color, Phase, Position, Ruleset, Stone, Validation, ValidationIssue};
pub use numeric::{COORDINATE_EPSILON, distance_to_segment, length as planar_length, length_below};
pub use stone_run::{StoneFit, StoneRun};
pub use voronoi::{Cell, Edge, EdgeSource, Geometry, Point, compute as voronoi_geometry};
