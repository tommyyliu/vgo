//! Time `links` on late-game positions, beside the legacy two-placement test
//! and the raster it feeds.
//!
//! Each call gets a fresh copy of the position, so the legal index and cells
//! the calculation reads are built inside the timed region, as on a leaf's
//! first raster. `--warm` builds them first instead, the case of a position
//! search has already indexed.
//!
//!     vgo-connectivity [--positions PATH] [--seconds S] [--warm]

use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::Parser;
use vgo_bench::load;
use vgo_core::{LinkKind, Position, legacy_connectivity, links};
use vgo_raster::{RasterConfig, RasterKind, rasterize_any_into};

#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
struct Arguments {
    /// Fixture positions, one per line.
    #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/../../performance/late-positions.txt"))]
    positions: PathBuf,
    /// Time budget per measurement and board size.
    #[arg(long, default_value_t = 2.0)]
    seconds: f64,
    /// Build each position's legal index and cells before timing.
    #[arg(long)]
    warm: bool,
}

/// A copy of `position` with none of its derived caches.
fn fresh(position: &Position) -> Position {
    position.with_stones_public(position.stones().to_vec())
}

/// Median microseconds per position over passes of `work`.
fn time(budget: Duration, positions: &[Position], warm: bool, work: &dyn Fn(&Position)) -> f64 {
    let pass = || {
        let copies: Vec<Position> = positions.iter().map(fresh).collect();
        if warm {
            for copy in &copies {
                black_box(copy.legal_index());
                black_box(links(copy).len());
            }
        }
        let started = Instant::now();
        copies.iter().for_each(work);
        started.elapsed().as_secs_f64()
    };
    pass();
    let mut passes = Vec::new();
    let started = Instant::now();
    while passes.len() < 3 || (started.elapsed() < budget && passes.len() < 200) {
        passes.push(pass());
    }
    passes.sort_by(f64::total_cmp);
    passes[passes.len() / 2] * 1e6 / positions.len() as f64
}

fn main() {
    let arguments = Arguments::parse();
    let positions = load(&arguments.positions);
    let budget = Duration::from_secs_f64(arguments.seconds);

    eprintln!(
        "board stones  links  cuttable  secure  permanent  legacy-connected  legacy-and-safe  legacy-only  safe-only  legacy-on-cuttable"
    );
    for position in &positions {
        let all = links(position);
        let count = |kind| all.iter().filter(|link| link.kind == kind).count();
        let legacy = legacy_connectivity::connected_pairs(position);
        let safe: std::collections::HashSet<(usize, usize)> = all
            .iter()
            .filter(|link| link.kind != LinkKind::Cuttable)
            .map(|link| (link.a, link.b))
            .collect();
        let cuttable: std::collections::HashSet<(usize, usize)> = all
            .iter()
            .filter(|link| link.kind == LinkKind::Cuttable)
            .map(|link| (link.a, link.b))
            .collect();
        let both = legacy.iter().filter(|pair| safe.contains(pair)).count();
        let on_cuttable = legacy.iter().filter(|pair| cuttable.contains(pair)).count();
        eprintln!(
            "r{:<4} {:>6} {:>6} {:>9} {:>7} {:>10} {:>17} {:>16} {:>12} {:>10} {:>19}",
            (1.0 / position.radius()).round(),
            position.stones().len(),
            all.len(),
            count(LinkKind::Cuttable),
            count(LinkKind::Secure),
            count(LinkKind::Permanent),
            legacy.len(),
            both,
            legacy.len() - both,
            safe.len() - both,
            on_cuttable,
        );
    }

    let mut groups: Vec<(String, Vec<Position>)> = Vec::new();
    for position in positions {
        let board = match (1.0 / position.radius()).round() as u32 {
            38 => "r38",
            18 => "r18",
            _ => "between",
        }
        .to_string();
        match groups.iter_mut().find(|(name, _)| *name == board) {
            Some((_, list)) => list.push(position),
            None => groups.push((board, vec![position])),
        }
    }
    eprintln!();
    for (board, positions) in &groups {
        let us = time(budget, positions, arguments.warm, &|position| {
            black_box(links(position));
        });
        eprintln!("{board:>8} links                   {us:>10.1} us/position");
        let us = time(budget, positions, arguments.warm, &|position| {
            black_box(legacy_connectivity::connected_pairs(position));
        });
        eprintln!("{board:>8} legacy two-placement    {us:>10.1} us/position");
        for kind in [
            RasterKind::CompactRadius,
            RasterKind::CompactSafe,
            RasterKind::CompactPermanent,
            RasterKind::CompactSplit,
            RasterKind::CompactLinks,
            RasterKind::CompactConnected,
        ] {
            let config = RasterConfig::square_of(128, kind);
            let mut data = vec![0.0f32; config.channels() * config.pixels()];
            let cell = std::cell::RefCell::new(&mut data);
            let us = time(budget, positions, arguments.warm, &|position| {
                rasterize_any_into(position, config, &mut cell.borrow_mut());
            });
            eprintln!(
                "{board:>8} raster {:<17} {us:>10.1} us/position",
                kind.as_str()
            );
        }
    }
}
