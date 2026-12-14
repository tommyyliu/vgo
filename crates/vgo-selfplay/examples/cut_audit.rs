//! For each discovery pair, play the exact vertex, its grid projection and the
//! original finalist, and report what each does to the links: enemy links
//! broken (a shared edge between two surviving enemy stones that no longer
//! exists), enemy cuttable links before, own cuttable links mended or cut,
//! and stones captured. Reads pairs JSONL on stdin, writes JSONL.
#![forbid(unsafe_code)]
#[path = "recheck/board.rs"]
mod board;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::{self, BufRead, Write};
use vgo_core::{Color, LinkKind, Position, links, place};

type Key = (u64, u64, u64, u64);

fn key(p: &Position, a: usize, b: usize) -> Key {
    let (s, t) = (p.stones()[a], p.stones()[b]);
    let (s, t) = if (s.x, s.y) < (t.x, t.y) {
        (s, t)
    } else {
        (t, s)
    };
    (s.x.to_bits(), s.y.to_bits(), t.x.to_bits(), t.y.to_bits())
}

/// Links of `color` keyed by their stones' coordinates, with their kind.
fn linked(p: &Position, color: Color) -> Vec<(Key, LinkKind)> {
    links(p)
        .into_iter()
        .filter(|l| p.stones()[l.a].color == color)
        .map(|l| (key(p, l.a, l.b), l.kind))
        .collect()
}

fn audit(p: &Position, x: f64, y: f64) -> Value {
    let me = p.to_move();
    let them = if me == Color::Black {
        Color::White
    } else {
        Color::Black
    };
    let Ok(result) = place(p, x, y) else {
        return json!({"illegal": true});
    };
    let after = &result.position;
    let alive: HashSet<(u64, u64)> = after
        .stones()
        .iter()
        .map(|s| (s.x.to_bits(), s.y.to_bits()))
        .collect();
    let survives = |k: &Key| alive.contains(&(k.0, k.1)) && alive.contains(&(k.2, k.3));
    let diff = |color: Color| {
        let before = linked(p, color);
        let now = linked(after, color);
        let broken = before
            .iter()
            .filter(|(k, _)| survives(k) && !now.iter().any(|(j, _)| j == k))
            .count();
        let weakest = |v: &[(Key, LinkKind)]| {
            v.iter()
                .filter(|(_, kind)| *kind == LinkKind::Cuttable)
                .count()
        };
        (broken, weakest(&before), weakest(&now))
    };
    let (enemy_broken, enemy_cuttable, enemy_cuttable_after) = diff(them);
    let (own_broken, own_cuttable, own_cuttable_after) = diff(me);
    json!({
        "enemy_broken": enemy_broken,
        "enemy_cuttable": [enemy_cuttable, enemy_cuttable_after],
        "own_broken": own_broken,
        "own_cuttable": [own_cuttable, own_cuttable_after],
        "captured": result.captured,
        "removed": result.removed.len(),
    })
}

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let p = board::position(&row);
        let mut record = json!({"game": row["game"]});
        for name in ["vertex", "projected", "incumbent"] {
            let xy = &row[name];
            let n = |i: usize| xy[i].as_str().unwrap().parse::<f64>().unwrap();
            record[name] = audit(&p, n(0), n(1));
        }
        writeln!(out, "{record}")?;
    }
    out.flush()
}
