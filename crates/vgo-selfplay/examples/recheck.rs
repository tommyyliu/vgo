//! Re-run mixed-board Gumbel searches and compare target choices at equal depth.
//! Input is JSONL from evaluation/recheck_sample.py. Output indices refer to
//! candidates in the same output record, including the explicit pass.
#![forbid(unsafe_code)]

#[path = "recheck/board.rs"]
mod board;
use board::position;
#[path = "recheck/continuations.rs"]
mod continuations;
#[path = "recheck/discovery.rs"]
mod discovery;
#[path = "recheck/precision.rs"]
mod precision;
#[path = "recheck/teacher.rs"]
mod teacher;

use clap::Parser;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    io::{self, BufRead},
    path::PathBuf,
    sync::Mutex,
    time::Duration,
};
use vgo_core::{Color, Phase};
use vgo_inference::{
    BatchedEvaluatorPool, BrokerConfig, OnnxBatchService, OnnxProvider, OnnxServiceConfig,
};
use vgo_raster::{RasterConfig, RasterKind, action_pixel};
use vgo_search::{Action, Evaluator, GumbelConfig, search_at_ply, search_with_evaluator};
use vgo_selfplay::generation::search_config;

#[derive(Parser)]
struct Args {
    model: PathBuf,
    cache: PathBuf,
    #[arg(long, default_value_t = 32)]
    workers: usize,
    #[arg(long, default_value_t = 640)]
    budget: u32,
    /// Allocate 2400 to the root and 300 to each of two competing moves.
    #[arg(long)]
    reserve: bool,
    /// Compare new candidate sources against another search of the original set.
    #[arg(long, conflicts_with = "reserve")]
    discover: bool,
    /// Play a matched trio from vertex_pairs.py to two passes or the recorded cap.
    #[arg(long, conflicts_with_all = ["discover","reserve"])]
    continuations: bool,
    /// Collect conditional comparisons from the top eight destination cells.
    #[arg(long,conflicts_with_all=["continuations","reserve","discover"])]
    precision_labels: bool,
    /// Collect root-wide forced choices for routing before Gumbel.
    #[arg(long, conflicts_with_all=["continuations","reserve","discover","precision_labels","precision_test"])]
    routing_labels: bool,
    /// Compare equal-budget roots, time one method or measure target coverage.
    #[arg(long,value_parser=["all","center","snap","ranked","zoom","coverage","cut-teacher","teacher","cpu","transfer","routes","shortlists","widths","gain128","gain256","gain512","gain","mean","upside"], conflicts_with_all=["continuations","reserve","discover","precision_labels"])]
    precision_test: Option<String>,
}

fn recheck(row: &Value, evaluator: &dyn Evaluator, args: &Args) -> Value {
    let budget = args.budget;
    let p = position(row);
    if let Some(mode) = &args.precision_test {
        if mode == "cut-teacher" {
            return teacher::cuts(&p, row, evaluator, args.budget);
        }
        if mode == "teacher" {
            return teacher::run(&p, row, evaluator, args.budget);
        }
        if mode == "cpu" {
            return precision::cpu(&p, row, evaluator);
        }
        if mode == "coverage" {
            return precision::coverage(&p, row, evaluator);
        }
        return precision::trial(&p, row, evaluator, budget, mode);
    }
    if args.routing_labels {
        return precision::routing_labels(&p, row, evaluator, args.budget);
    }
    if args.precision_labels {
        return precision::labels(&p, row, evaluator, args.budget);
    }
    let sign = if p.to_move() == Color::Black {
        1.0
    } else {
        -1.0
    };
    let seed = row["seed"].as_u64().unwrap();
    let ply = row["ply"].as_u64().unwrap().try_into().unwrap();
    if args.continuations {
        return continuations::run(&p, row, evaluator, budget);
    }
    let simulations = if args.reserve { 2400 } else { 3000 };
    let mut config = search_config(simulations, 16, 1.0, 30, 4, 321, 0.1, 6.0);
    config.gumbel = Some(GumbelConfig {
        considered: 32,
        noise_scale: 1.0,
        ..GumbelConfig::play()
    });
    let result = search_at_ply(&p, config, seed, evaluator, ply).unwrap();
    let children = &result.children;
    let policy = result.completed_q_policy.as_ref().unwrap();
    let most = children.iter().map(|c| c.visits).max().unwrap();
    let best = |scores: &[f64], filter: &dyn Fn(u32) -> bool| {
        (0..children.len())
            .filter(|&i| filter(children[i].visits))
            .max_by(|&i, &j| scores[i].total_cmp(&scores[j]).then(j.cmp(&i)))
            .unwrap()
    };
    let target = best(policy, &|_| true);
    let finalist = best(policy, &|n| n == most);
    let outside = best(policy, &|n| n < most);
    let played = children
        .iter()
        .position(|c| c.action == result.action)
        .unwrap();
    // log(target / prior) is the actual completed-Q bonus plus a constant.
    // Shrink deviations from its prior-weighted mean among visited actions.
    let bonuses: Vec<_> = children
        .iter()
        .zip(policy)
        .map(|(c, t)| (t / c.prior).ln())
        .collect();
    assert!(bonuses.iter().all(|x| x.is_finite()));
    let mut weight = 0.0;
    let mut center = 0.0;
    for (c, b) in children.iter().zip(&bonuses).filter(|(c, _)| c.visits > 0) {
        center += c.prior * b;
        weight += c.prior;
    }
    center /= weight;
    let shrink = |k: f64| {
        let scores: Vec<_> = children
            .iter()
            .zip(&bonuses)
            .map(|(c, b)| {
                let n = f64::from(c.visits);
                c.prior.ln() + (b - center) * n / (n + k)
            })
            .collect();
        best(&scores, &|_| true)
    };
    let mild = shrink(18.0);
    let strong = shrink(55.0);
    // A fresh PUCT tree after forcing each move. Pair seeds across alternatives,
    // keeping the root search and the two follow-up draws separate.
    let seeds = [seed ^ 0xa54ff53a5f1d36f1, seed ^ 0x510e527fade682d1];
    let force = |action: Action, count, s| {
        let next = action.apply(&p);
        let verify = search_config(count, 16, 0.0, 0, 4, 321, 0.0, 6.0);
        sign * if next.position.phase() == Phase::Finished {
            next.analysis.outcome.black_utility()
        } else {
            search_with_evaluator(&next.position, verify, s, evaluator)
                .unwrap()
                .root_black_value()
        }
    };
    if args.discover {
        let trial = discovery::Trial {
            position: &p,
            evaluator,
            seed,
            budget,
            seeds,
            force: &force,
        };
        return trial.run(row, &result, finalist);
    }
    let mut checks = vec![None; children.len()];
    let mut decider = vec![None; children.len()];
    let mut choices = vec![finalist, outside];
    if args.reserve {
        for &i in &choices {
            decider[i] = Some(force(children[i].action, 300, seed ^ 0x9b05688c2b3e6c1f));
        }
    } else {
        choices.extend([played, mild, strong]);
    }
    for i in choices {
        if checks[i].is_none() {
            checks[i] = Some(seeds.map(|s| force(children[i].action, budget, s)));
        }
    }
    let grid = RasterConfig::square(128);
    let candidates: Vec<_> = children
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (cell, point) = match c.action {
                Action::Pass => (grid.pixels(), None),
                Action::Place(a) => (action_pixel(a.x, a.y, grid), Some([a.x, a.y])),
            };
            json!({"cell":cell,"point":point,"prior":c.prior,"n":c.visits,"q":sign*c.black_value,
               "pi":policy[i],"checks":checks[i],"decider":decider[i]})
        })
        .collect();
    json!({"game":row["game"],"ply":ply,"budget":budget,"target":target,"played":played,
           "finalist":finalist,"outside":outside,"mild":mild,"strong":strong,"candidates":candidates})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    assert!(args.workers > 0 && args.budget > 0);
    let digest = format!("{:x}", Sha256::digest(std::fs::read(&args.model)?));
    let service = OnnxBatchService::load(&OnnxServiceConfig {
        policy: Some(RasterConfig::square(128)),
        model: args.model.clone(),
        raster: RasterConfig::square_of(128, RasterKind::CompactSafe),
        maximum_batch: 32,
        provider: OnnxProvider::TensorRt,
        device_id: 0,
        fp16: true,
        cache_directory: args.cache.clone(),
    })?;
    let pool = BatchedEvaluatorPool::spawn(
        BrokerConfig {
            maximum_delay: Duration::from_millis(1),
            queue_capacity: 128,
        },
        vec![service],
    )?;
    let input = Mutex::new(io::BufReader::new(io::stdin()).lines());
    std::thread::scope(|scope| {
        for _ in 0..args.workers {
            scope.spawn(|| {
                loop {
                    let Some(line) = input.lock().unwrap().next() else {
                        break;
                    };
                    let row: Value = serde_json::from_str(&line.unwrap()).unwrap();
                    assert_eq!(row["model"], digest);
                    println!("{}", recheck(&row, &pool, &args));
                }
            });
        }
    });
    Ok(())
}
