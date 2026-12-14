//! For each discovery pair, count the exact points each vertex source offers
//! and whether the selected vertex is among them. The legality grid matches
//! play (128 x 128, coarse 16); logits do not matter here.
#![forbid(unsafe_code)]
#[path = "recheck/board.rs"]
mod board;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use vgo_core::Point;
use vgo_search::{FineGrid, precision::vertices::VertexSource};

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let p = board::position(&row);
        let grid = FineGrid::build(&p, 128, 128, 16, |_, _| 0.0);
        let n = |i: usize| row["vertex"][i].as_str().unwrap().parse::<f64>().unwrap();
        let target = Point::new(n(0), n(1));
        let mut record = json!({"game": row["game"], "stones": p.stones().len()});
        for (name, source) in [
            ("all", VertexSource::All),
            ("cuts", VertexSource::Cuts),
            ("sharp", VertexSource::Sharp),
        ] {
            let points = source.points(&p, &grid);
            let hit = points
                .iter()
                .any(|q| (q.x - target.x).hypot(q.y - target.y) < 1e-4 * p.radius());
            record[name] = json!({"count": points.len(), "hit": hit});
        }
        writeln!(out, "{record}")?;
    }
    out.flush()
}
