use serde_json::Value;
use vgo_core::{Color, Position, Stone};

pub(super) fn position(row: &Value) -> Position {
    let number = |x: &Value| x.as_str().unwrap().parse::<f64>().unwrap();
    let color = |x: &Value| match x.as_u64() {
        Some(0) => Color::Black,
        Some(1) => Color::White,
        _ => panic!("invalid colour"),
    };
    let stones = row["stones"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Stone::new(number(&s[0]), number(&s[1]), color(&s[2])))
        .collect();
    Position::new(number(&row["radius"]), stones, color(&row["turn"]))
        .with_komi(number(&row["komi"]))
        .with_passes(row["passes"].as_u64().unwrap().try_into().unwrap())
}
