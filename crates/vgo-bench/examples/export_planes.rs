//! Write positions and their `compact-links` raster as JSON, for the plane viewer.
//!
//! Per position: stones, Voronoi cells, every link with its exact kind, the
//! legacy two-placement pairs, and the eleven raster planes exactly as the model
//! receives them at 128. Binary planes are bit-packed (row-major, most
//! significant bit first) and base64-encoded; the ridge plane is quantised to a
//! byte per cell; the three constant planes are single numbers.
//!
//!     cargo run --release -p vgo-bench --example export_planes -- OUT.json

use std::fmt::Write as _;

use vgo_core::{Analysis, Color, LinkKind, Position, Stone, legacy_connectivity, links};
use vgo_raster::{RasterConfig, RasterKind, rasterize_any_into};

const SIZE: usize = 128;

fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            if i <= chunk.len() {
                out.push(TABLE[((n >> shift) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn bits(plane: &[f32]) -> String {
    let mut bytes = vec![0u8; plane.len().div_ceil(8)];
    for (index, value) in plane.iter().enumerate() {
        if *value > 0.5 {
            bytes[index / 8] |= 0x80 >> (index % 8);
        }
    }
    base64(&bytes)
}

fn json(name: &str, note: &str, position: &Position) -> String {
    let config = RasterConfig::square_of(SIZE, RasterKind::CompactLinks);
    let pixels = config.pixels();
    let mut data = vec![0.0f32; config.channels() * pixels];
    rasterize_any_into(position, config, &mut data);
    let plane = |index: usize| &data[index * pixels..(index + 1) * pixels];

    let mut out = String::new();
    let mover = if position.to_move() == Color::Black {
        "black"
    } else {
        "white"
    };
    write!(
        out,
        "{{\"name\":{name:?},\"note\":{note:?},\"radius\":{},\"mover\":\"{mover}\",\"stones\":[",
        position.radius()
    )
    .unwrap();
    let stones: Vec<String> = position
        .stones()
        .iter()
        .map(|s| {
            format!(
                "[{:.6},{:.6},{}]",
                s.x,
                s.y,
                u8::from(s.color == Color::White)
            )
        })
        .collect();
    out += &stones.join(",");
    out += "],\"cells\":[";
    let analysis = Analysis::new(position);
    let cells: Vec<String> = analysis
        .geometry
        .cells
        .iter()
        .map(|cell| {
            let points: Vec<String> = cell
                .polygon
                .iter()
                .map(|p| format!("{:.5},{:.5}", p.x, p.y))
                .collect();
            format!("[{}]", points.join(","))
        })
        .collect();
    out += &cells.join(",");
    out += "],\"links\":[";
    let all: Vec<String> = links(position)
        .iter()
        .map(|link| {
            let kind = match link.kind {
                LinkKind::Cuttable => 0,
                LinkKind::Secure => 1,
                LinkKind::Permanent => 2,
            };
            format!("[{},{},{kind}]", link.a, link.b)
        })
        .collect();
    out += &all.join(",");
    out += "],\"legacy\":[";
    let legacy: Vec<String> = legacy_connectivity::connected_pairs(position)
        .iter()
        .map(|(a, b)| format!("[{a},{b}]"))
        .collect();
    out += &legacy.join(",");
    let ridge: Vec<u8> = plane(2)
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    write!(
        out,
        "],\"size\":{SIZE},\"planes\":{{\"ours\":\"{}\",\"theirs\":\"{}\",\"ridge\":\"{}\",\"settled\":\"{}\",\
         \"ourSafe\":\"{}\",\"ourCut\":\"{}\",\"theirSafe\":\"{}\",\"theirCut\":\"{}\"}},\
         \"scalars\":{{\"komi\":{},\"pass\":{},\"radius\":{}}}}}",
        bits(plane(0)),
        bits(plane(1)),
        base64(&ridge),
        bits(plane(3)),
        bits(plane(7)),
        bits(plane(8)),
        bits(plane(9)),
        bits(plane(10)),
        plane(4)[0],
        plane(5)[0],
        plane(6)[0],
    )
    .unwrap();
    out
}

/// A small hand-built board showing each kind of link on its own.
fn teaching_position() -> Position {
    let r = 1.0 / 18.0;
    let stone = |x: f64, y: f64, c: Color| Stone::new(x, y, c);
    let b = Color::Black;
    let w = Color::White;
    let stones = vec![
        // Black pairs on open board: 2.5r (permanent), 3.2r (secure), 4.4r (cuttable).
        stone(0.15, 0.30, b),
        stone(0.15 + 2.5 * r, 0.30, b),
        stone(0.15, 0.62, b),
        stone(0.15 + 3.2 * r, 0.62, b),
        stone(0.56, 0.30, b),
        stone(0.56 + 4.4 * r, 0.30, b),
        // White pairs by the bottom wall, 3.6r apart: 1.5r off it (permanent)
        // and touching it (cuttable).
        stone(0.52, 1.0 - 1.5 * r, w),
        stone(0.52 + 3.6 * r, 1.0 - 1.5 * r, w),
        stone(0.10, 1.0 - r, w),
        stone(0.10 + 3.6 * r, 1.0 - r, w),
    ];
    Position::new(r, stones, Color::Black).with_komi(0.02)
}

fn main() {
    let out = std::env::args().nth(1).expect("output path");
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../performance/");
    let late = vgo_bench::load(std::path::Path::new(&format!("{root}late-positions.txt")));
    let stages = vgo_bench::load(std::path::Path::new(&format!("{root}positions.txt")));
    let middle = stages
        .iter()
        .filter(|p| (1.0 / p.radius()).round() as u32 == 38)
        .min_by_key(|p| (p.stones().len() as i64 - 110).abs())
        .expect("a 1/38 middle game");
    let entries = [
        json(
            "Each kind of link",
            "A hand-built 1/18 board",
            &teaching_position(),
        ),
        json(
            "Big board, late",
            "Final position of a self-play game",
            &late[0],
        ),
        json("Big board, middle game", "Self-play position", middle),
        json(
            "Big board, densest",
            "Final position of a self-play game",
            &late[7],
        ),
        json(
            "1/28, late",
            "Final position of a self-play game",
            &late[12],
        ),
        json(
            "Small board, late",
            "Final position of a self-play game",
            &late[9],
        ),
    ];
    std::fs::write(&out, format!("[\n{}\n]\n", entries.join(",\n"))).expect("write");
    eprintln!("wrote {} positions to {out}", entries.len());
}
