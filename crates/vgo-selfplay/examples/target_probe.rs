//! Compare two policies crossed with two value heads on identical boards.
//! Force each distinct move under a third frozen evaluator with shared seeds.
#[path = "recheck/board.rs"]
mod board;
use clap::Parser;
use serde_json::{Value, json};
use std::{
    io::{self, BufRead},
    path::PathBuf,
    sync::Mutex,
    time::Duration,
};
use vgo_core::{Color, Phase, Point, Position};
use vgo_inference::{
    BatchedEvaluatorPool, BrokerConfig, OnnxBatchService, OnnxProvider, OnnxServiceConfig,
};
use vgo_raster::{RasterConfig, RasterKind};
use vgo_search::{
    Action, Evaluation, EvaluationError, Evaluator, FineGrid, Policy, search_with_evaluator,
};
use vgo_selfplay::generation::search_config;

#[derive(Parser)]
struct Args {
    old: PathBuf,
    new: PathBuf,
    judge: PathBuf,
    cache: PathBuf,
    #[arg(long, default_value_t = 32)]
    workers: usize,
    #[arg(long, default_value_t = 400)]
    simulations: u32,
    #[arg(long, default_value_t = 320)]
    check: u32,
}
struct Mix<'a> {
    policy: &'a dyn Evaluator,
    value: &'a dyn Evaluator,
}
impl Evaluator for Mix<'_> {
    fn begin_search(&self, p: &Position) {
        self.policy.begin_search(p);
        self.value.begin_search(p);
    }
    fn evaluate(&self, p: &Position) -> Result<Evaluation, EvaluationError> {
        let mut e = self.policy.evaluate(p)?;
        e.current_value = self.value.evaluate(p)?.current_value;
        Ok(e)
    }
    fn evaluate_batch(&self, ps: &[Position]) -> Result<Vec<Evaluation>, EvaluationError> {
        let mut out = self.policy.evaluate_batch(ps)?;
        for (e, v) in out.iter_mut().zip(self.value.evaluate_batch(ps)?) {
            e.current_value = v.current_value;
        }
        Ok(out)
    }
}
/// The ordinary interior search draws cells from fine_grid, then assigns
/// priors to the resulting children (including pass) with logit.
struct SplitPolicy {
    sampler: Evaluation,
    prior: Evaluation,
}
impl Policy for SplitPolicy {
    fn logit(&self, action: Action) -> f64 {
        self.prior.policy_logit(action)
    }
    fn fine_grid(&self, p: &Position, coarse: usize) -> Option<FineGrid> {
        self.sampler.fine_grid(p, coarse)
    }
}
struct Split<'a> {
    old: &'a dyn Evaluator,
    new: &'a dyn Evaluator,
    old_sampler: bool,
}
impl Split<'_> {
    fn combine(&self, old: Evaluation, new: Evaluation) -> Evaluation {
        let value = new.current_value;
        let (sampler, prior) = if self.old_sampler {
            (old, new)
        } else {
            (new, old)
        };
        Evaluation::new(value, Box::new(SplitPolicy { sampler, prior }))
    }
}
impl Evaluator for Split<'_> {
    fn begin_search(&self, p: &Position) {
        self.old.begin_search(p);
        self.new.begin_search(p);
    }
    fn evaluate(&self, p: &Position) -> Result<Evaluation, EvaluationError> {
        Ok(self.combine(self.old.evaluate(p)?, self.new.evaluate(p)?))
    }
    fn evaluate_batch(&self, ps: &[Position]) -> Result<Vec<Evaluation>, EvaluationError> {
        let old = self.old.evaluate_batch(ps)?;
        let new = self.new.evaluate_batch(ps)?;
        assert_eq!(old.len(), new.len());
        Ok(old
            .into_iter()
            .zip(new)
            .map(|(o, n)| self.combine(o, n))
            .collect())
    }
}
/// Use a different proposal policy for the first evaluation of each search.
/// Every node keeps the value of the interior evaluator.
struct RootSwap<'a> {
    root_policy: &'a dyn Evaluator,
    interior: &'a dyn Evaluator,
    first: std::sync::atomic::AtomicBool,
}
impl Evaluator for RootSwap<'_> {
    fn begin_search(&self, p: &Position) {
        self.first.store(true, std::sync::atomic::Ordering::Relaxed);
        self.root_policy.begin_search(p);
        self.interior.begin_search(p);
    }
    fn evaluate(&self, p: &Position) -> Result<Evaluation, EvaluationError> {
        let mut e = self.interior.evaluate(p)?;
        if self.first.swap(false, std::sync::atomic::Ordering::Relaxed) {
            let v = e.current_value;
            e = self.root_policy.evaluate(p)?;
            e.current_value = v;
        }
        Ok(e)
    }
    fn evaluate_batch(&self, ps: &[Position]) -> Result<Vec<Evaluation>, EvaluationError> {
        assert!(!self.first.load(std::sync::atomic::Ordering::Relaxed));
        self.interior.evaluate_batch(ps)
    }
}
fn opening(
    row: &Value,
    old: &dyn Evaluator,
    new: &dyn Evaluator,
    judge: &dyn Evaluator,
    args: &Args,
) -> Value {
    let n = row["width"].as_f64().unwrap();
    let mut p = Position::new(1. / n, Vec::new(), Color::Black).with_komi(28. / (n * n));
    let seed = row["seed"].as_u64().unwrap();
    let side = if row["seat"] == "B" {
        Color::Black
    } else {
        Color::White
    };
    let pv = Mix {
        policy: new,
        value: old,
    };
    let vp = Mix {
        policy: old,
        value: new,
    };
    let split = Split {
        old,
        new,
        old_sampler: row["mode"] == "old_sampler",
    };
    let (root_policy, interior): (&dyn Evaluator, &dyn Evaluator) =
        match row["mode"].as_str().unwrap() {
            "old_sampler" | "old_prior" => (new, &split),
            "old_inner" => (new, &vp),
            "new_inner" => (old, &pv),
            "new_root" => (new, old),
            _ => (old, new),
        };
    let root = RootSwap {
        root_policy,
        interior,
        first: std::sync::atomic::AtomicBool::new(true),
    };
    let player = match row["mode"].as_str().unwrap() {
        "policy" => &pv as &dyn Evaluator,
        "value" => &vp as &dyn Evaluator,
        "both" => new,
        "old_root" | "new_root" | "old_inner" | "new_inner" | "old_sampler" | "old_prior" => {
            &root as &dyn Evaluator
        }
        _ => panic!("unknown mode"),
    };
    let mut config = search_config(args.simulations, 16, 0., 0, 4, 321, 0., 4.);
    config
        .apply_options("gumbel=32,gumbel-refine=ranked")
        .unwrap();
    let mut trace = Vec::new();
    for _ in 0..row["plies"].as_u64().unwrap() {
        let turn = p.to_move() == side;
        let eval = if turn { player } else { old };
        let res = search_with_evaluator(&p, config, seed, eval).unwrap();
        let xy = match res.action {
            Action::Pass => None,
            Action::Place(q) => Some([q.x.to_string(), q.y.to_string()]),
        };
        let sign = if side == Color::Black { 1. } else { -1. };
        let selected = res
            .children
            .iter()
            .find(|a| a.action == res.action)
            .unwrap();
        trace.push(json!({"point":xy,"candidate":turn,"prior":selected.prior,"root":sign*res.root_black_value()}));
        p = res.action.apply(&p).position;
        if p.phase() == Phase::Finished {
            break;
        }
    }
    let sign = if side == p.to_move() { 1. } else { -1. };
    let scores = [old, new, judge].map(|e| {
        if p.phase() == Phase::Finished {
            (if side == Color::Black { 1. } else { -1. })
                * vgo_core::Analysis::new(&p).outcome.black_utility()
        } else {
            sign * e.evaluate(&p).unwrap().current_value
        }
    });
    json!({"config":row,"trace":trace,"scores":scores})
}

fn compare(
    row: &Value,
    old: &dyn Evaluator,
    new: &dyn Evaluator,
    judge: &dyn Evaluator,
    args: &Args,
) -> Value {
    if row["mode"].is_string() {
        return opening(row, old, new, judge, args);
    }
    let p = board::position(row);
    let seed = row["game"].as_u64().unwrap() ^ 0xb3fa34780587;
    let mut config = search_config(args.simulations, 16, 0., 0, 4, 321, 0., 4.);
    config
        .apply_options("gumbel=32,gumbel-refine=ranked")
        .unwrap();
    let sign = if p.to_move() == Color::Black { 1. } else { -1. };
    let mut moves = vec![];
    let mut results = vec![];
    let mut measure = |action: Action| {
        if let Some(i) = moves.iter().position(|&a| a == action) {
            return i;
        }
        let child = action.apply(&p);
        let checked = [0x9b05688c2b3e6c1fu64, 0x5be0cd19137e2179].map(|k| {
            sign * if child.position.phase() == Phase::Finished {
                child.analysis.outcome.black_utility()
            } else {
                search_with_evaluator(
                    &child.position,
                    search_config(args.check, 16, 0., 0, 4, 321, 0., 6.),
                    seed ^ k,
                    judge,
                )
                .unwrap()
                .root_black_value()
            }
        });
        let xy = match action {
            Action::Pass => None,
            Action::Place(q) => Some([q.x.to_string(), q.y.to_string()]),
        };
        moves.push(action);
        results.push(json!({"point":xy,"checks":checked}));
        moves.len() - 1
    };
    let pv = Mix {
        policy: new,
        value: old,
    };
    let vp = Mix {
        policy: old,
        value: new,
    };
    let mut decisions = vec![];
    for evaluator in [old, &pv, &vp, new] {
        let root = search_with_evaluator(&p, config, seed, evaluator).unwrap();
        let m = measure(root.action);
        decisions.push(json!({"id":m,"root":sign*root.root_black_value()}));
    }
    let extra: Vec<_> = row["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|xy| {
            measure(if xy.is_null() {
                Action::Pass
            } else {
                Action::Place(Point::new(
                    xy[0].as_str().unwrap().parse().unwrap(),
                    xy[1].as_str().unwrap().parse().unwrap(),
                ))
            })
        })
        .collect();
    json!({"id":row["id"],"decisions":decisions,"extra":extra,"moves":results})
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    assert!(args.workers > 0);
    let load = |model: &PathBuf| -> Result<_, Box<dyn std::error::Error>> {
        let service = OnnxBatchService::load(&OnnxServiceConfig {
            policy: Some(RasterConfig::square(128)),
            model: model.clone(),
            raster: RasterConfig::square_of(128, RasterKind::CompactSafe),
            maximum_batch: 32,
            provider: OnnxProvider::TensorRt,
            device_id: 0,
            fp16: true,
            cache_directory: args.cache.clone(),
        })?;
        Ok(BatchedEvaluatorPool::spawn(
            BrokerConfig {
                maximum_delay: Duration::from_millis(1),
                queue_capacity: 256,
            },
            vec![service],
        )?)
    };
    let old = load(&args.old)?;
    let new = load(&args.new)?;
    let judge = load(&args.judge)?;
    let lines = Mutex::new(io::BufReader::new(io::stdin()).lines());
    std::thread::scope(|scope| {
        for _ in 0..args.workers {
            scope.spawn(|| {
                loop {
                    let Some(line) = lines.lock().unwrap().next() else {
                        break;
                    };
                    let row: Value = serde_json::from_str(&line.unwrap()).unwrap();
                    println!("{}", compare(&row, &old, &new, &judge, &args));
                }
            });
        }
    });
    Ok(())
}
