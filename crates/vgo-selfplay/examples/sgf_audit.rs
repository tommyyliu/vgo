//! Replay arena SGFs under the rules and classify every move by its exact
//! contacts (stones touched plus walls) and the links it changes: enemy links
//! broken and own cuttable links mended. Prints one JSON line per move.
//!
//! Usage: sgf_audit FILE.sgf...   The candidate's colour is read from the
//! arena's file name (`candB` / `candW`).
#![forbid(unsafe_code)]
use serde_json::json;
use std::collections::HashSet;
use std::io::{self, Write};
use vgo_core::{Color, LinkKind, Position, links, pass, place};

fn key(p: &Position, a: usize, b: usize) -> (u64, u64, u64, u64) {
    let (s, t) = (p.stones()[a], p.stones()[b]);
    let (s, t) = if (s.x, s.y) < (t.x, t.y) {
        (s, t)
    } else {
        (t, s)
    };
    (s.x.to_bits(), s.y.to_bits(), t.x.to_bits(), t.y.to_bits())
}

fn field<'a>(sgf: &'a str, tag: &str) -> &'a str {
    let start = sgf.find(&format!("{tag}[")).unwrap() + tag.len() + 1;
    &sgf[start..start + sgf[start..].find(']').unwrap()]
}

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for path in std::env::args().skip(1) {
        let sgf = std::fs::read_to_string(&path)?;
        let candidate = if path.contains("candB") {
            Color::Black
        } else {
            Color::White
        };
        let radius: f64 = field(&sgf, "RA").parse().unwrap();
        let komi: f64 = field(&sgf, "KM").parse().unwrap();
        let mut p = Position::new(radius, vec![], Color::Black).with_komi(komi);
        let mut ply = 0;
        for node in sgf.split(';').skip(2) {
            let (Some(open), Some(close)) = (node.find('['), node.find(']')) else {
                continue;
            };
            let body = &node[open + 1..close];
            let side = if node.starts_with('B') {
                Color::Black
            } else {
                Color::White
            };
            assert_eq!(side, p.to_move(), "{path}: turn order");
            if body.is_empty() {
                p = pass(&p).unwrap().position;
                ply += 1;
                continue;
            }
            let (x, y) = body.split_once(',').unwrap();
            let (x, y): (f64, f64) = (x.parse().unwrap(), y.parse().unwrap());
            let touch = p
                .stones()
                .iter()
                .filter(|s| ((s.x - x).hypot(s.y - y) - 2.0 * radius).abs() < 1e-9)
                .count();
            let walls = [x, y]
                .iter()
                .filter(|v| (**v - radius).abs() < 1e-9 || (1.0 - radius - **v).abs() < 1e-9)
                .count();
            let before = links(&p);
            let Ok(result) = place(&p, x, y) else {
                writeln!(
                    out,
                    "{}",
                    json!({"file": path, "ply": ply, "illegal": true})
                )?;
                break;
            };
            let after = &result.position;
            let alive: HashSet<(u64, u64)> = after
                .stones()
                .iter()
                .map(|s| (s.x.to_bits(), s.y.to_bits()))
                .collect();
            let now: Vec<_> = links(after)
                .iter()
                .map(|l| (key(after, l.a, l.b), l.kind))
                .collect();
            let mut broken = 0;
            let mut mended = 0;
            for l in &before {
                let k = key(&p, l.a, l.b);
                let colour = p.stones()[l.a].color;
                let survives = alive.contains(&(k.0, k.1)) && alive.contains(&(k.2, k.3));
                let later = now.iter().find(|(j, _)| *j == k).map(|x| x.1);
                if colour != side && survives && later.is_none() {
                    broken += 1;
                }
                if colour == side
                    && l.kind == LinkKind::Cuttable
                    && later.is_some_and(|kind| kind > LinkKind::Cuttable)
                {
                    mended += 1;
                }
            }
            writeln!(
                out,
                "{}",
                json!({
                    "file": path, "ply": ply, "candidate": side == candidate,
                    "touch": touch, "walls": walls,
                    "broken": broken, "mended": mended, "captured": result.captured,
                })
            )?;
            p = result.position;
            ply += 1;
        }
    }
    out.flush()
}
