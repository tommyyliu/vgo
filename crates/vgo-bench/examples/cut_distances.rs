use vgo_core::*;
fn main() {
    let positions = vgo_bench::load(std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../performance/late-positions.txt"
    )));
    for position in &positions {
        let stones = position.stones();
        let r = position.radius();
        let mut d1 = Vec::new();
        let mut d2 = Vec::new();
        let mut illegal = 0;
        for a in 0..stones.len() {
            for b in a + 1..stones.len() {
                let (p, q) = (stones[a], stones[b]);
                if p.color != q.color {
                    continue;
                }
                let s = planar_length(p.x - q.x, p.y - q.y);
                if s < SAFE_PAIR_DISTANCE * r || s > MAX_PAIR_CUT_DISTANCE * r {
                    continue;
                }
                let m = Point::new((p.x + q.x) / 2.0, (p.y + q.y) / 2.0);
                let one = nearest_legal_placement(position, m);
                if !one.legal {
                    illegal += 1;
                    continue;
                }
                d1.push(planar_length(one.point.x - m.x, one.point.y - m.y) / r);
                let mut w = stones.to_vec();
                w.push(Stone::new(one.point.x, one.point.y, p.color.other()));
                let probe = position.with_stones_public(w);
                let two = nearest_legal_placement(&probe, m);
                if two.legal {
                    d2.push(planar_length(two.point.x - m.x, two.point.y - m.y) / r);
                }
            }
        }
        let q = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            if v.is_empty() {
                return String::new();
            }
            format!(
                "med {:.1} p90 {:.1} max {:.1} >3:{:.0}% >6:{:.0}%",
                v[v.len() / 2],
                v[v.len() * 9 / 10],
                v[v.len() - 1],
                100.0 * v.iter().filter(|x| **x > 3.0).count() as f64 / v.len() as f64,
                100.0 * v.iter().filter(|x| **x > 6.0).count() as f64 / v.len() as f64
            )
        };
        println!(
            "r{} {} stones, {} illegal | first {} | second {}",
            (1.0 / r).round(),
            stones.len(),
            illegal,
            q(&mut d1),
            q(&mut d2)
        );
    }
}
