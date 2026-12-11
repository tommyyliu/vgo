//! Time `connected_pairs` against its reference on late-game positions.
//!
//! Every variant is first checked against `connected_pairs_reference` on every
//! position, pair for pair, and the run stops on any disagreement: a faster form
//! that changes the answer changes what the network was shown.
//!
//! Each call gets a fresh copy of the position, so a variant that leans on the
//! position's cached legal index pays to build it, as a leaf would on its first
//! raster. `--warm` builds that index outside the timed region instead, the
//! case of a position search has already indexed.
//!
//!     vgo-connectivity [--positions PATH] [--seconds S] [--warm]

use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::Parser;
use vgo_bench::load;
use vgo_core::{
    MAX_PAIR_CUT_DISTANCE, Position, SAFE_PAIR_DISTANCE, connected_pairs, connected_pairs_indexed,
    connected_pairs_local, connected_pairs_reach, connected_pairs_reference,
    connected_pairs_within, planar_length,
};
use vgo_raster::{RasterConfig, RasterKind, rasterize_any_into};

#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
struct Arguments {
    /// Fixture positions, one per line.
    #[arg(long, default_value = concat!(env!("CARGO_MANIFEST_DIR"), "/../../performance/late-positions.txt"))]
    positions: PathBuf,
    /// Time budget per variant and board size.
    #[arg(long, default_value_t = 2.0)]
    seconds: f64,
    /// Build each position's legal index before timing.
    #[arg(long)]
    warm: bool,
    /// Time only the variants whose name contains this. All are still checked.
    #[arg(long)]
    only: Option<String>,
}

type Variant = (&'static str, fn(&Position) -> Vec<(usize, usize)>);

const VARIANTS: &[Variant] = &[
    ("reference", connected_pairs_reference),
    ("connected_pairs", connected_pairs),
    ("indexed", connected_pairs_indexed),
    ("local_5", |position| connected_pairs_local(position, 5.0)),
    ("local_6", |position| connected_pairs_local(position, 6.0)),
    ("local_8", |position| connected_pairs_local(position, 8.0)),
    ("within_3", |position| connected_pairs_within(position, 3.0)),
    ("within_4", |position| connected_pairs_within(position, 4.0)),
    ("within_6", |position| connected_pairs_within(position, 6.0)),
    ("reach", connected_pairs_reach),
];

/// A copy of `position` with none of its derived caches.
fn fresh(position: &Position) -> Position {
    position.with_stones_public(position.stones().to_vec())
}

/// Median microseconds for one pass over `positions`, divided per position.
fn time(budget: Duration, positions: &[Position], warm: bool, work: &dyn Fn(&Position)) -> f64 {
    let pass = || {
        let copies: Vec<Position> = positions.iter().map(fresh).collect();
        if warm {
            copies.iter().for_each(|copy| {
                black_box(copy.legal_index());
            });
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

    eprintln!("board stones  safe  between  connected");
    for position in &positions {
        let stones = position.stones();
        let radius = position.radius();
        let (mut safe, mut between) = (0, 0);
        for a in 0..stones.len() {
            for b in (a + 1)..stones.len() {
                if stones[a].color != stones[b].color {
                    continue;
                }
                let d = planar_length(stones[a].x - stones[b].x, stones[a].y - stones[b].y);
                if d < SAFE_PAIR_DISTANCE * radius {
                    safe += 1;
                } else if d <= MAX_PAIR_CUT_DISTANCE * radius {
                    between += 1;
                }
            }
        }
        let reference = connected_pairs_reference(position);
        eprintln!(
            "r{:<4} {:>6} {:>5} {:>8} {:>10}",
            (1.0 / radius).round(),
            stones.len(),
            safe,
            between,
            reference.len()
        );
        for (name, variant) in VARIANTS {
            let answer = variant(&fresh(position));
            assert_eq!(
                answer,
                reference,
                "{name} disagrees with the reference at r{} with {} stones",
                (1.0 / radius).round(),
                stones.len()
            );
        }
    }
    for position in &positions {
        let mut total = [0.0; 5];
        for _ in 0..20 {
            let t = vgo_core::indexed_stage_times(&fresh(position));
            for i in 0..5 {
                total[i] += t[i] / 20.0;
            }
        }
        eprintln!(
            "stages r{:<3} {:>4} stones: index {:>6.0} first {:>6.0} extend {:>6.0} second {:>6.0} boundary {:>6.0} us",
            (1.0 / position.radius()).round(),
            position.stones().len(),
            total[0] * 1e6,
            total[1] * 1e6,
            total[2] * 1e6,
            total[3] * 1e6,
            total[4] * 1e6
        );
    }
    for position in &positions {
        let mut counts = [0; 4];
        let _ = vgo_core::connected_pairs_reach_counted(&fresh(position), &mut counts);
        eprintln!(
            "paths r{:<3} {:>4} stones: not adjacent {:>4}  nothing in reach {:>4}  one placement {:>4}  two {:>4}",
            (1.0 / position.radius()).round(),
            position.stones().len(),
            counts[0],
            counts[1],
            counts[2],
            counts[3]
        );
    }
    eprintln!("every variant agrees with the reference on every position\n");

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
    for (board, positions) in &groups {
        for (name, variant) in VARIANTS {
            if arguments
                .only
                .as_deref()
                .is_some_and(|only| !name.contains(only))
            {
                continue;
            }
            let us = time(budget, positions, arguments.warm, &|position| {
                black_box(variant(position));
            });
            eprintln!("{board:>8} {name:<24} {us:>10.1} us/position");
        }
        for kind in [RasterKind::CompactRadius, RasterKind::CompactConnected] {
            let config = RasterConfig::square_of(128, kind);
            let mut data = vec![0.0f32; config.channels() * config.pixels()];
            let cell = std::cell::RefCell::new(&mut data);
            let us = time(budget, positions, arguments.warm, &|position| {
                rasterize_any_into(position, config, &mut cell.borrow_mut());
                black_box(&cell);
            });
            eprintln!(
                "{board:>8} raster {:<17} {us:>10.1} us/position",
                kind.as_str()
            );
        }
    }
}
