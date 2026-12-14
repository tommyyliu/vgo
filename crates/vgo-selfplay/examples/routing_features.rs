//! Convert joined routing labels and boards from stdin to rows of little-endian f64s.
#![forbid(unsafe_code)]
#[path = "recheck/board.rs"]
mod board;
use serde_json::Value;
use std::io::{self, BufRead, Write};
use vgo_core::Point;
use vgo_search::precision::routing::features;

fn point(v: &Value) -> Point {
    let coord = |i: usize| v[i].as_str().unwrap().parse::<f64>().unwrap();
    Point::new(coord(0), coord(1))
}

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (g, line) in io::stdin().lock().lines().enumerate() {
        let row: Value = serde_json::from_str(&line?)?;
        let p = board::position(&row);
        let cells = row["cells"].as_array().unwrap();
        let prior = |c: &Value| c["prior"].as_f64().unwrap();
        let total = cells.iter().map(prior).sum::<f64>();
        for (k, c) in cells.iter().enumerate() {
            let moves = c["moves"].as_array().unwrap();
            let base = point(&moves[0]);
            for (j, m) in moves.iter().enumerate() {
                let x = features(
                    &p,
                    point(m),
                    base,
                    (prior(c) / prior(&cells[0])).ln(),
                    (prior(c) / total).ln(),
                );
                let meta = [
                    g as f64,
                    k as f64,
                    j as f64,
                    c["ranked"].as_f64().unwrap(),
                    c["snap"].as_f64().unwrap(),
                    m[2].as_f64().unwrap(),
                ];
                for v in meta.into_iter().chain(x) {
                    out.write_all(&v.to_le_bytes())?;
                }
            }
        }
    }
    out.flush()
}
