#![forbid(unsafe_code)]

use std::{
    cell::RefCell,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use clap::{ArgAction, Parser};
use vgo_core::{Color, Outcome, Point, Position, Ruleset};
use vgo_inference::{
    BatchedEvaluatorPool, BrokerConfig, OnnxBatchService, OnnxProvider, OnnxServiceConfig,
};
use vgo_raster::{RasterConfig, RasterKind};
use vgo_search::{
    Action, EvaluationError, Evaluator, NaiveEvaluator, ReusableSearch, ReuseMetrics, SearchConfig,
    search_for_duration, search_with_evaluator,
};
use vgo_selfplay::{RandomStop, award_by_area, play_game as run_playout};

// Rasters are allocated by actors and freed by the broker, and a move churns
// position state: mimalloc measured 3-9% faster than glibc here, and no worse on
// 32 threads.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Debug, Parser)]
#[command(about = "Run a color-swapped held-out arena for an ONNX candidate")]
struct Arguments {
    #[arg(long)]
    candidate: PathBuf,
    /// Channel layout the candidate was exported with. Each model reads only
    /// its own layout, so two models with different layouts can still play:
    /// both see the same positions, each rendered the way it was trained to read.
    #[arg(long, default_value = "semantic")]
    candidate_raster_kind: RasterKind,
    /// Layout of the --opponent models: omit for the candidate's, give once for
    /// all of them, or once per --opponent, in the same order, when the
    /// opponents were trained on different layouts.
    #[arg(long)]
    opponent_raster_kind: Vec<RasterKind>,
    /// Input size for every --opponent. Defaults to --resolution. Like the
    /// layout, it is a property of each export, so a 128 and a 256 model can
    /// meet: each reads the same position rendered at its own size.
    #[arg(long)]
    opponent_resolution: Option<usize>,
    /// Repeatable. Each opponent plays `--pairs` color-swapped pairs against the
    /// same loaded candidate and emits its own JSON record. Batching them here
    /// amortizes the provider's per-process model load and warmup, which is
    /// ~21s against ~0.93s per additional pair: six opponents in one process
    /// costs about what one does. Omit entirely to play the naive evaluator.
    #[arg(long)]
    opponent: Vec<PathBuf>,
    #[arg(long, default_value_t = 16)]
    pairs: usize,
    #[arg(long, default_value_t = 16)]
    simulations: u32,
    /// Equal advisory wall-time budget for both seats; simulations remains a ceiling.
    /// Root plus one round is guaranteed and a pending inference round may overrun.
    #[arg(long)]
    move_time_ms: Option<u64>,
    /// Retain the candidate seat's subtree across actual moves (arena only).
    #[arg(long)]
    tree_reuse: bool,
    /// Independently enable reuse for the opponent seat.
    #[arg(long)]
    opponent_tree_reuse: bool,
    #[arg(long, default_value_t = 4096)]
    reuse_maximum_nodes: usize,
    /// Tracked retained payload per seat; excludes allocator overhead.
    #[arg(long, default_value_t = 256)]
    reuse_maximum_mib: usize,
    /// Simulations for the opponent seat, when it should differ from the
    /// candidate's. Ratings need both seats equal, so this is not for measuring
    /// strength -- it is for asking what search itself is worth: play a model
    /// against *itself* at two budgets and the score is how much the extra
    /// search buys on top of the network's own priors. A plateau where doubling
    /// search changes nothing says the targets can no longer improve on the
    /// policy that generated them. Defaults to `--simulations`.
    #[arg(long)]
    opponent_simulations: Option<u32>,
    /// Fine cells per coarse sampling region; zero uses legacy candidates.
    #[arg(long, default_value_t = 0)]
    coarse_pool: usize,
    /// Most candidates a node may hold, capping progressive widening.
    ///
    /// Widening wants `2 * sqrt(visits)`, so the default 96 binds at the root
    /// from 3200 simulations up. Breadth costs almost nothing -- evaluations
    /// scale with simulations, not candidates -- so this redistributes the same
    /// visits over more moves rather than buying more of them.
    #[arg(long, default_value_t = 96)]
    maximum_candidates: usize,
    /// Candidate ceiling for the opponent seat, when it should differ. Pair it
    /// with an equal `--simulations` on both sides to ask what the breadth /
    /// depth split is worth at a fixed compute budget.
    #[arg(long)]
    opponent_maximum_candidates: Option<usize>,
    /// Coefficient on progressive widening: a node wants
    /// `coefficient * visits^exponent` candidates.
    ///
    /// This, not `--maximum-candidates`, is the knob that explores *wider* than
    /// the default. The ceiling can only hold widening back -- raising it above
    /// what the formula asks for changes nothing, because the formula never
    /// requests more than its own value, so both seats run an identical search
    /// and the match is 50% by construction. Sweeping this instead gives both
    /// sides of the breadth/depth curve.
    #[arg(long, default_value_t = 2.0)]
    widening_coefficient: f64,
    /// Widening coefficient for the opponent seat, when it should differ.
    #[arg(long)]
    opponent_widening_coefficient: Option<f64>,
    /// Uniform mass mixed into the root's candidate proposal, in [0, 1).
    ///
    /// Floors the rate at which moves the policy has written off get proposed.
    /// Rating it here measures the cost in *play*; whether it helps is a
    /// question about the training targets it diversifies, which only a
    /// generate-and-train comparison can answer.
    #[arg(long, default_value_t = 0.0)]
    root_exploration_noise: f64,
    /// Root exploration noise for the opponent seat, when it should differ.
    #[arg(long)]
    opponent_root_exploration_noise: Option<f64>,
    /// Low-budget search options, comma-separated: `fpu=R`, `top=K`,
    /// `prior-ties`, `gumbel=M` with `gumbel-noise=S`, `gumbel-visit-offset=C`,
    /// `gumbel-value-scale=C`, `gumbel-raw-values`, and experimental
    /// `gumbel-refine=snap|ranked|zoom|gain|gainN|mean|upside` and `rank-replies`
    /// with a positive coarse pool. See
    /// `SearchConfig::apply_options`. Empty is the plain search.
    #[arg(long, default_value = "")]
    search_options: String,
    /// Search options for the opponent seat. Defaults to `--search-options`,
    /// so pass an empty string to give the opponent the plain search.
    #[arg(long)]
    opponent_search_options: Option<String>,
    /// Leaves evaluated together per simulation round; above one a single game
    /// keeps that many evaluations in flight. It changes which nodes get
    /// explored, so both seats want the same value -- except when the width
    /// itself is what is being measured, which is what the opponent override
    /// below is for.
    #[arg(long, default_value_t = 1)]
    leaf_batch: usize,
    /// Leaf batch for the opponent seat. Defaults to `--leaf-batch`, so leaving
    /// it unset keeps the seats identical.
    #[arg(long)]
    opponent_leaf_batch: Option<usize>,
    /// Cap on game length.
    ///
    /// The default suits the mini board and nothing else. Generation scales its
    /// own cap by `(reference / radius)^2` because a board holds about `1/r^2`
    /// stones -- 70 plies at 1/18, 312 at 1/38 -- and this binary takes a flat
    /// number instead, since it plays one fixed radius. Match what generation
    /// would use for `--radius`, or the match is not measuring the same game:
    /// set to 200 on a 1/18 board, two thirds of every game was both sides
    /// shuffling in a full board, and White passed 78 of its 100 moves.
    #[arg(long = "max-plies", default_value_t = 48)]
    maximum_plies: u32,
    /// Concurrent games.
    ///
    /// This binary intermittently aborts with `corrupted double-linked list`
    /// during teardown, at 8 threads and at 16. It happens *after* the JSON is
    /// written, so results survive and `failures` still reads 0 -- three
    /// 48-game matches at 8 threads, two exited cleanly and one aborted with
    /// identical settings. A first pass at documenting this called 8 "measured
    /// good" on the strength of the two clean runs; it is not, the fault is
    /// simply intermittent.
    ///
    /// So: check the exit code, not just `failures`, and treat a run that
    /// aborts as suspect even though its numbers look complete. The corruption
    /// is in teardown rather than in play, which is why the games themselves
    /// have matched expectations so far -- but that is an observation, not a
    /// guarantee.
    #[arg(long, default_value_t = 8)]
    threads: usize,
    /// Placement grid the policy head emits; independent of the render
    /// resolution. Must match the value the model was exported with.
    #[arg(long, default_value_t = 32)]
    policy_resolution: usize,
    #[arg(long, default_value_t = 96)]
    resolution: usize,
    #[arg(long, default_value_t = 1.0 / 6.0)]
    radius: f64,
    /// Komi every arena game is played at.
    ///
    /// Rating at komi 0 measures a model outside the distribution it trained
    /// on: generation draws komi per game, and at 0 the game is not close to
    /// balanced -- Black took 85% of the lowest bucket in the run this was
    /// built for. Fixed rather than drawn so both seats of a colour-swapped
    /// pair face the same game.
    #[arg(long, default_value_t = 0.0)]
    komi: f64,
    /// After a side has passed this many times running, each further pass by
    /// it ends the game with `--random-stop-probability`, awarded by area: the
    /// rule self-play uses, so a rating measures the game being trained. 0 is
    /// off. See `vgo_selfplay::RandomStop`.
    #[arg(long, default_value_t = 0)]
    random_stop_after: u32,
    #[arg(long, default_value_t = 0.25)]
    random_stop_probability: f64,
    /// Which rules to play. Must match the models being compared: a result
    /// measured under one ruleset says nothing about play under the other.
    #[arg(long, default_value = "vgo")]
    ruleset: Ruleset,
    #[arg(long, default_value_t = 900_001)]
    seed: u64,
    #[arg(long, default_value_t = 8)]
    maximum_batch: usize,
    #[arg(long, default_value_t = 1)]
    delay_ms: u64,
    #[arg(long, default_value = "tensorrt")]
    provider: OnnxProvider,
    #[arg(long, default_value_t = 0)]
    device_id: i32,
    #[arg(long, default_value_t = true, action = ArgAction::Set)]
    fp16: bool,
    #[arg(long, default_value = "artifacts/onnx-cache")]
    cache_directory: PathBuf,
    /// Write each game as SGF here. Off by default; a rating pass is cheap
    /// enough to record and its games are the evidence behind the number.
    #[arg(long)]
    sgf_directory: Option<PathBuf>,
}

#[derive(Clone)]
struct GameResult {
    /// Pair order, which is stable where finishing order is not.
    game: usize,
    outcome: Outcome,
    candidate_color: Color,
    plies: u32,
    /// The moves played, kept only when `--sgf-directory` asks for them.
    ///
    /// Arena games are few -- a rating pass is hundreds where self-play is
    /// hundreds of thousands -- and they are the ones worth reading, because
    /// they are what a rating is computed from. An undecided rate has no
    /// explanation without them.
    moves: Vec<(Color, Option<Point>)>,
    // Candidate, opponent. Timed search can exceed its advisory deadline while
    // a broker round is pending, so report actual work and elapsed search time.
    searches: [SeatSearches; 2],
    /// Ended by the random stop during a one-sided pass streak.
    random_stop: bool,
}

#[derive(Clone, Copy, Default)]
struct SeatSearches {
    moves: u64,
    simulations: u64,
    milliseconds: f64,
    maximum_milliseconds: f64,
    reuse: ReuseMetrics,
}

impl SeatSearches {
    /// Fold one game's search totals into a match's.
    fn absorb(&mut self, game: Self) {
        self.moves += game.moves;
        self.simulations += game.simulations;
        self.milliseconds += game.milliseconds;
        self.maximum_milliseconds = self.maximum_milliseconds.max(game.maximum_milliseconds);
        self.reuse.searches += game.reuse.searches;
        self.reuse.hits += game.reuse.hits;
        self.reuse.inherited_visits += game.reuse.inherited_visits;
        self.reuse.advances += game.reuse.advances;
        self.reuse.advance_hits += game.reuse.advance_hits;
        self.reuse.limit_drops += game.reuse.limit_drops;
        self.reuse.advance_nanoseconds += game.reuse.advance_nanoseconds;
        self.reuse.maximum_retained_nodes = self
            .reuse
            .maximum_retained_nodes
            .max(game.reuse.maximum_retained_nodes);
        self.reuse.maximum_retained_bytes = self
            .reuse
            .maximum_retained_bytes
            .max(game.reuse.maximum_retained_bytes);
    }

    fn record(&mut self, simulations: u32, milliseconds: f64) {
        self.moves += 1;
        self.simulations += u64::from(simulations);
        self.milliseconds += milliseconds;
        self.maximum_milliseconds = self.maximum_milliseconds.max(milliseconds);
    }

    fn json(self) -> serde_json::Value {
        let count = self.moves.max(1) as f64;
        serde_json::json!({"moves": self.moves,
            "average_simulations": self.simulations as f64 / count,
            "average_search_ms": self.milliseconds / count,
            "maximum_search_ms": self.maximum_milliseconds,
            "reuse": {"searches": self.reuse.searches, "hits": self.reuse.hits,
                "inherited_visits": self.reuse.inherited_visits,
                "advances": self.reuse.advances, "advance_hits": self.reuse.advance_hits,
                "limit_drops": self.reuse.limit_drops,
                "advance_ms": self.reuse.advance_nanoseconds as f64 / 1e6,
                "maximum_retained_nodes": self.reuse.maximum_retained_nodes,
                "maximum_retained_payload_bytes": self.reuse.maximum_retained_bytes}})
    }
}

fn load_model(
    model: PathBuf,
    kind: RasterKind,
    resolution: usize,
    arguments: &Arguments,
) -> Result<BatchedEvaluatorPool, EvaluationError> {
    let service = OnnxBatchService::load(&OnnxServiceConfig {
        model,
        raster: RasterConfig::square_of(resolution, kind),
        policy: Some(RasterConfig::square(arguments.policy_resolution)),
        maximum_batch: arguments.maximum_batch,
        provider: arguments.provider,
        device_id: arguments.device_id,
        fp16: arguments.fp16,
        cache_directory: arguments.cache_directory.clone(),
    })?;
    BatchedEvaluatorPool::spawn(
        BrokerConfig {
            maximum_delay: Duration::from_millis(arguments.delay_ms),
            queue_capacity: (arguments.threads * 4).max(arguments.maximum_batch * 2),
        },
        vec![service],
    )
}

fn search_config(
    simulations: u32,
    coarse_pool: usize,
    leaf_batch: usize,
    maximum_candidates: usize,
    widening_coefficient: f64,
    root_exploration_noise: f64,
    options: &str,
) -> SearchConfig {
    let mut config = SearchConfig::canary(simulations);
    config
        .apply_options(options)
        .expect("search options are checked by validate_arguments");
    config.maximum_candidates = maximum_candidates.max(config.initial_candidates);
    config.widening_coefficient = widening_coefficient;
    config.root_exploration_noise = root_exploration_noise;
    config.coarse_pool = coarse_pool;
    config.leaf_batch = leaf_batch.max(1);
    config
}

fn validate_arguments(arguments: &Arguments) -> Result<(), &'static str> {
    if !matches!(arguments.opponent_raster_kind.len(), 0 | 1)
        && arguments.opponent_raster_kind.len() != arguments.opponent.len()
    {
        return Err("give --opponent-raster-kind once, or once per --opponent");
    }
    if arguments.reuse_maximum_nodes == 0
        || arguments.reuse_maximum_mib == 0
        || arguments
            .reuse_maximum_mib
            .checked_mul(1024 * 1024)
            .is_none()
    {
        return Err("tree reuse limits must be positive and fit in memory size");
    }
    if (arguments.tree_reuse && arguments.root_exploration_noise != 0.0)
        || (arguments.opponent_tree_reuse
            && arguments
                .opponent_root_exploration_noise
                .unwrap_or(arguments.root_exploration_noise)
                != 0.0)
    {
        return Err("tree reuse requires zero root exploration noise for that seat");
    }
    for options in
        std::iter::once(&arguments.search_options).chain(arguments.opponent_search_options.as_ref())
    {
        let mut config = SearchConfig::canary(1);
        if config.apply_options(options).is_err() {
            return Err("--search-options and --opponent-search-options must parse");
        }
        if arguments.coarse_pool == 0
            && config.gumbel.is_some_and(|g| {
                g.rank_replies || g.refinement != vgo_search::precision::Refinement::Center
            })
        {
            return Err("gumbel-refine and rank-replies require a positive --coarse-pool");
        }
    }
    let gumbel = |options: &str| {
        let mut config = SearchConfig::canary(1);
        config.apply_options(options).is_ok() && config.gumbel.is_some()
    };
    if (arguments.tree_reuse && gumbel(&arguments.search_options))
        || (arguments.opponent_tree_reuse
            && gumbel(
                arguments
                    .opponent_search_options
                    .as_deref()
                    .unwrap_or(&arguments.search_options),
            ))
    {
        return Err("tree reuse does not support a Gumbel root");
    }
    if !(0.0..=1.0).contains(&arguments.random_stop_probability) {
        return Err("random stop probability must be in [0, 1]");
    }
    if arguments.pairs == 0
        || arguments.simulations == 0
        || arguments.maximum_plies == 0
        || arguments.threads == 0
        || arguments.maximum_batch == 0
        || arguments.resolution == 0
        || arguments.policy_resolution == 0
        || arguments.device_id < 0
    {
        return Err("arena counts, simulations, and dimensions must be positive");
    }
    if arguments.opponent_resolution == Some(0) {
        return Err("--opponent-resolution must be positive");
    }
    if arguments
        .opponent_resolution
        .is_some_and(|size| size < arguments.policy_resolution)
    {
        return Err("--opponent-resolution must not be below --policy-resolution");
    }
    if arguments.opponent_simulations == Some(0) {
        return Err("--opponent-simulations must be positive");
    }
    if arguments.move_time_ms == Some(0) {
        return Err("--move-time-ms must be positive");
    }
    if arguments.coarse_pool > arguments.policy_resolution {
        return Err("--coarse-pool must not exceed --policy-resolution");
    }
    if !arguments.radius.is_finite() || arguments.radius <= 0.0 || arguments.radius >= 0.5 {
        return Err("--radius must be finite and between zero and one half");
    }
    Ok(())
}

/// One game as SGF, in the dialect `js-app/src/io/vgo-sgf.js` reads.
///
/// Coordinates print with `{}` rather than a fixed precision: placements come
/// from a continuous space and a snapped move can sit within 1e-6 of a
/// constraint, so a rounded file would not reload as the position that was
/// played. Rust's float Display is already the shortest round-tripping form.
fn game_sgf(result: &GameResult, radius: f64, komi: f64) -> String {
    let mut text = format!("(;FF[4]GM[VGO]SZ[1]RA[{radius}]KM[{komi}]PL[B]");
    for (colour, action) in &result.moves {
        let tag = match colour {
            Color::Black => "B",
            Color::White => "W",
        };
        match action {
            Some(point) => {
                text.push_str(&format!(";{tag}[{},{}]", point.x, point.y));
            }
            None => text.push_str(&format!(";{tag}[]")),
        }
    }
    // Result in SGF's own vocabulary, so a reader knows how the game ended
    // rather than inferring it from the move count.
    let outcome = match result.outcome.winner {
        Some(Color::Black) => format!("B+{:.3}", result.outcome.margin),
        Some(Color::White) => format!("W+{:.3}", result.outcome.margin),
        None => "0".to_owned(),
    };
    text.push_str(&format!("RE[{outcome}])"));
    text
}

/// One seat's search settings, resolved once from the flags. Index 0 is the
/// candidate and index 1 its opponent, which falls back to the candidate's
/// settings for any flag left unset.
struct Seat<'a> {
    evaluator: &'a dyn Evaluator,
    config: SearchConfig,
    tree_reuse: bool,
}

fn seats<'a>(
    candidate: &'a BatchedEvaluatorPool,
    opponent: Option<&'a BatchedEvaluatorPool>,
    naive: &'a NaiveEvaluator,
    arguments: &Arguments,
) -> [Seat<'a>; 2] {
    [
        Seat {
            evaluator: candidate,
            config: search_config(
                arguments.simulations,
                arguments.coarse_pool,
                arguments.leaf_batch,
                arguments.maximum_candidates,
                arguments.widening_coefficient,
                arguments.root_exploration_noise,
                &arguments.search_options,
            ),
            tree_reuse: arguments.tree_reuse,
        },
        Seat {
            evaluator: opponent.map_or(naive as &dyn Evaluator, |pool| pool),
            config: search_config(
                arguments
                    .opponent_simulations
                    .unwrap_or(arguments.simulations),
                arguments.coarse_pool,
                arguments
                    .opponent_leaf_batch
                    .unwrap_or(arguments.leaf_batch),
                arguments
                    .opponent_maximum_candidates
                    .unwrap_or(arguments.maximum_candidates),
                arguments
                    .opponent_widening_coefficient
                    .unwrap_or(arguments.widening_coefficient),
                arguments
                    .opponent_root_exploration_noise
                    .unwrap_or(arguments.root_exploration_noise),
                arguments
                    .opponent_search_options
                    .as_deref()
                    .unwrap_or(&arguments.search_options),
            ),
            tree_reuse: arguments.opponent_tree_reuse,
        },
    ]
}

fn play_game(
    seats: &[Seat<'_>; 2],
    game: usize,
    candidate_color: Color,
    seed: u64,
    arguments: &Arguments,
) -> Result<GameResult, EvaluationError> {
    let record_moves = arguments.sgf_directory.is_some();
    let move_time = arguments.move_time_ms.map(Duration::from_millis);
    let mut moves: Vec<(Color, Option<Point>)> = Vec::new();
    let mut searches = [SeatSearches::default(); 2];
    let trees = RefCell::new([0, 1].map(|_| {
        ReusableSearch::new(
            arguments.reuse_maximum_nodes,
            arguments.reuse_maximum_mib * 1024 * 1024,
        )
    }));
    let playout = run_playout(
        Position::new(arguments.radius, Vec::new(), Color::Black)
            .with_ruleset(arguments.ruleset)
            .with_komi(arguments.komi),
        arguments.maximum_plies,
        (arguments.random_stop_after > 0).then_some((
            RandomStop {
                after: arguments.random_stop_after,
                probability: arguments.random_stop_probability,
            },
            seed,
        )),
        |position, ply| {
            let index = usize::from(position.to_move() != candidate_color);
            let seat = &seats[index];
            let started = Instant::now();
            let result = if seat.tree_reuse {
                trees.borrow_mut()[index].search(
                    position,
                    seat.config,
                    seed,
                    index as u64,
                    ply,
                    seat.evaluator,
                    move_time,
                )
            } else if let Some(limit) = move_time {
                search_for_duration(position, seat.config, seed, seat.evaluator, limit)
            } else {
                search_with_evaluator(position, seat.config, seed, seat.evaluator)
            }?;
            let milliseconds = started.elapsed().as_secs_f64() * 1000.0;
            searches[index].record(result.stats.simulations, milliseconds);
            Ok(result)
        },
        |step| {
            for (seat, tree) in seats.iter().zip(trees.borrow_mut().iter_mut()) {
                if seat.tree_reuse {
                    tree.advance(step.action, &step.transition.position);
                }
            }
            if record_moves {
                moves.push((
                    step.position.to_move(),
                    match step.action {
                        Action::Place(point) => Some(point),
                        Action::Pass => None,
                    },
                ));
            }
        },
    )?;
    // A game that runs out of plies is awarded by area, the same rule self-play
    // uses. Discarding it instead is not neutral: at a 100-ply cap 69% of arena
    // games went undecided, and the ones that survive are those that resolve
    // quickly, which reflects playing style rather than strength.
    // A rating pass cannot afford to refuse: a discarded arena game is a
    // missing result, not a lost sample, and the games it refuses are exactly
    // the close ones between similar models that a rating most needs.
    let outcome = playout
        .outcome
        .unwrap_or_else(|| award_by_area(&playout.final_position));
    for (seat, tree) in searches.iter_mut().zip(trees.borrow().iter()) {
        seat.reuse = tree.metrics();
    }
    Ok(GameResult {
        game,
        outcome,
        candidate_color,
        plies: playout.stats.plies,
        moves,
        searches,
        random_stop: playout.random_stop,
    })
}

fn wilson_interval(points: f64, games: usize) -> (f64, f64) {
    if games == 0 {
        return (0.0, 1.0);
    }
    let count = games as f64;
    let proportion = points / count;
    let z = 1.959_963_984_540_054;
    let denominator = 1.0 + z * z / count;
    let center = (proportion + z * z / (2.0 * count)) / denominator;
    let margin = z
        * ((proportion * (1.0 - proportion) / count + z * z / (4.0 * count * count)).sqrt())
        / denominator;
    ((center - margin).max(0.0), (center + margin).min(1.0))
}

/// The layout of the `index`th --opponent, as --opponent-raster-kind gives it.
fn opponent_raster_kind(arguments: &Arguments, index: usize) -> RasterKind {
    match arguments.opponent_raster_kind.as_slice() {
        [] => arguments.candidate_raster_kind,
        [kind] => *kind,
        kinds => kinds[index],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments = Arc::new(Arguments::parse());
    if let Err(message) = validate_arguments(&arguments) {
        return Err(message.into());
    }
    let candidate = load_model(
        arguments.candidate.clone(),
        arguments.candidate_raster_kind,
        arguments.resolution,
        &arguments,
    )?;
    // One record per opponent, or a single naive-evaluator record when none are
    // given. The candidate is loaded once and reused across every match.
    let opponents: Vec<Option<PathBuf>> = if arguments.opponent.is_empty() {
        vec![None]
    } else {
        arguments.opponent.iter().cloned().map(Some).collect()
    };
    for (index, opponent_path) in opponents.into_iter().enumerate() {
        let opponent = opponent_path
            .clone()
            .map(|model| {
                load_model(
                    model,
                    opponent_raster_kind(&arguments, index),
                    arguments
                        .opponent_resolution
                        .unwrap_or(arguments.resolution),
                    &arguments,
                )
            })
            .transpose()?;
        // Distinct seeds per opponent, or every match would replay one game set.
        let seed_base = arguments.seed + (index as u64) * 1_000_003;
        run_match(
            &arguments,
            &candidate,
            opponent.as_ref(),
            opponent_path.as_deref(),
            seed_base,
        )?;
    }
    Ok(())
}

/// The running score of a match, printed to stderr as each game finishes.
///
/// The JSON record lands only when the whole match is done, and a 1/38 match
/// runs for an hour, so without this a match in progress says nothing -- not
/// how far along it is, not which way it is going, not whether it is hung.
#[derive(Default)]
struct Tally {
    finished: usize,
    wins: usize,
    losses: usize,
    draws: usize,
}

impl Tally {
    fn record(&mut self, result: &GameResult, games: usize, started: Instant, label: &str) {
        self.finished += 1;
        let verdict = match result.outcome.winner {
            Some(winner) if winner == result.candidate_color => {
                self.wins += 1;
                "won"
            }
            Some(_) => {
                self.losses += 1;
                "lost"
            }
            None => {
                self.draws += 1;
                "drew"
            }
        };
        let score = (self.wins as f64 + 0.5 * self.draws as f64) / self.finished as f64;
        let elapsed = started.elapsed().as_secs_f64();
        let remaining = elapsed / self.finished as f64 * (games - self.finished) as f64;
        let seat = if result.candidate_color == Color::Black {
            "B"
        } else {
            "W"
        };
        eprintln!(
            "[arena] {label} game {}/{games}: candidate ({seat}) {verdict} in {} plies | \
             {}-{}-{} score {score:.3} | {:.1}m elapsed, ~{:.1}m left",
            self.finished,
            result.plies,
            self.wins,
            self.losses,
            self.draws,
            elapsed / 60.0,
            remaining / 60.0,
        );
    }
}

/// Play one match on `--threads` workers and return its games in pair order.
fn play_match(
    arguments: &Arc<Arguments>,
    candidate: &BatchedEvaluatorPool,
    opponent: Option<&BatchedEvaluatorPool>,
    label: &str,
    seed_base: u64,
    started: Instant,
) -> Result<Vec<GameResult>, EvaluationError> {
    let games = arguments.pairs * 2;
    let next_game = AtomicUsize::new(0);
    let tally = Mutex::new(Tally::default());
    let mut results = thread::scope(|scope| {
        let worker = || {
            let naive = NaiveEvaluator;
            let seats = seats(candidate, opponent, &naive, arguments);
            let mut results = Vec::new();
            loop {
                let game = next_game.fetch_add(1, Ordering::Relaxed);
                if game >= games {
                    return Ok::<_, EvaluationError>(results);
                }
                let candidate_color = if game.is_multiple_of(2) {
                    Color::Black
                } else {
                    Color::White
                };
                let seed = seed_base + (game / 2) as u64;
                let result = play_game(&seats, game, candidate_color, seed, arguments)?;
                tally
                    .lock()
                    .expect("arena tally")
                    .record(&result, games, started, label);
                results.push(result);
            }
        };
        let handles = (0..arguments.threads)
            .map(|_| scope.spawn(worker))
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("arena worker"))
            .collect::<Result<Vec<_>, _>>()
    })?
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    results.sort_by_key(|result| result.game);
    Ok(results)
}

fn write_sgfs(
    directory: &std::path::Path,
    results: &[GameResult],
    opponent_path: Option<&std::path::Path>,
    arguments: &Arguments,
) -> std::io::Result<()> {
    std::fs::create_dir_all(directory)?;
    // The opponent names the match; no path is the naive player.
    let label = opponent_path
        .and_then(|path| path.parent())
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str())
        .unwrap_or("naive");
    for result in results {
        let seat = match result.candidate_color {
            Color::Black => "B",
            Color::White => "W",
        };
        // Every game is decided now, so "decided" says nothing. What is
        // worth finding in a directory listing is which games stalled to
        // the cap rather than ending on their own.
        let status = if result.random_stop {
            "stopped"
        } else if result.plies >= arguments.maximum_plies {
            "capped"
        } else {
            "natural"
        };
        let index = result.game;
        let path = directory.join(format!("{label}-game{index:03}-cand{seat}-{status}.sgf"));
        std::fs::write(path, game_sgf(result, arguments.radius, arguments.komi))?;
    }
    Ok(())
}

/// What a match's games add up to.
#[derive(Default)]
struct MatchTotals {
    wins: usize,
    losses: usize,
    draws: usize,
    points: f64,
    plies: u64,
    /// Games that ran out of plies rather than ending on their own. A hundred
    /// plies is far past where the board settles, so a high share means the
    /// sides are stalling rather than that the game is long.
    capped: usize,
    /// Games ended by the random stop.
    random_stops: usize,
    searches: [SeatSearches; 2],
}

impl MatchTotals {
    fn new(results: &[GameResult], maximum_plies: u32) -> Self {
        let mut totals = Self::default();
        for result in results {
            for (total, game) in totals.searches.iter_mut().zip(result.searches) {
                total.absorb(game);
            }
            totals.plies += u64::from(result.plies);
            totals.capped += usize::from(result.plies >= maximum_plies && !result.random_stop);
            totals.random_stops += usize::from(result.random_stop);
            match result.outcome.winner {
                Some(winner) if winner == result.candidate_color => {
                    totals.wins += 1;
                    totals.points += 1.0;
                }
                Some(_) => totals.losses += 1,
                None => {
                    totals.draws += 1;
                    totals.points += 0.5;
                }
            }
        }
        totals
    }
}

fn run_match(
    arguments: &Arc<Arguments>,
    candidate: &BatchedEvaluatorPool,
    opponent: Option<&BatchedEvaluatorPool>,
    opponent_path: Option<&std::path::Path>,
    seed_base: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    // Broker counters are cumulative over the process, and the candidate is
    // shared across every opponent, so report this match's delta.
    let baseline = candidate.metrics();
    let started = Instant::now();
    let label = opponent_path
        .and_then(|path| path.file_stem())
        .and_then(|name| name.to_str())
        .map_or_else(|| "vs naive".to_owned(), |name| format!("vs {name}"));
    let results = play_match(arguments, candidate, opponent, &label, seed_base, started)?;
    let elapsed = started.elapsed().as_secs_f64();
    if let Some(directory) = arguments.sgf_directory.as_ref() {
        write_sgfs(directory, &results, opponent_path, arguments)?;
    }
    let totals = MatchTotals::new(&results, arguments.maximum_plies);
    let games = results.len();
    let score = totals.points / games as f64;
    let interval = wilson_interval(totals.points, games);
    let candidate_metrics = candidate.metrics().delta_since(baseline);
    let opponent_name = if opponent_path.is_some() {
        "onnx"
    } else {
        "naive"
    };
    let opponent_model = opponent_path
        .map(|path| path.display().to_string())
        .unwrap_or_default();
    println!(
        concat!(
            "{{\n",
            "  \"schema\": \"vgo.arena.v1\",\n",
            // Which model played the candidate seat. Without it a record says
            // who was beaten but not by whom, so a history of matches cannot be
            // assembled into a rating graph -- which is what
            // `evaluation/ratings.py` needs now that the loop samples opponents
            // instead of always using one anchor.
            "  \"candidate_model\": \"{}\",\n",
            "  \"opponent\": \"{}\",\n",
            "  \"opponent_model\": \"{}\",\n",
            "  \"pairs\": {},\n",
            "  \"games\": {},\n",
            // Every game is decided: one that reaches the cap is awarded by area.
            "  \"completed\": {},\n",
            "  \"truncated\": 0,\n",
            "  \"reached_ply_cap\": {},\n",
            "  \"random_stops\": {},\n",
            "  \"candidate_wins\": {},\n",
            "  \"candidate_losses\": {},\n",
            "  \"draws\": {},\n",
            "  \"candidate_score\": {:.6},\n",
            "  \"score_ci95\": [{:.6}, {:.6}],\n",
            "  \"simulations_per_move\": {},\n",
            "  \"move_time_ms\": {},\n",
            "  \"candidate_search\": {},\n",
            "  \"opponent_search\": {},\n",
            "  \"opponent_simulations_per_move\": {},\n",
            "  \"coarse_pool\": {},\n",
            "  \"search_options\": {},\n",
            "  \"opponent_search_options\": {},\n",
            "  \"average_plies\": {:.3},\n",
            "  \"wall_seconds\": {:.6},\n",
            "  \"model_evaluations\": {},\n",
            "  \"model_batches\": {},\n",
            "  \"encoding_seconds\": {:.3},\n",
            "  \"queue_seconds\": {:.3},\n",
            "  \"inference_seconds\": {:.3},\n",
            "  \"failures\": {}\n",
            "}}"
        ),
        arguments.candidate.display(),
        opponent_name,
        opponent_model,
        arguments.pairs,
        games,
        games,
        totals.capped,
        totals.random_stops,
        totals.wins,
        totals.losses,
        totals.draws,
        score,
        interval.0,
        interval.1,
        arguments.simulations,
        arguments
            .move_time_ms
            .map_or_else(|| "null".to_owned(), |value| value.to_string()),
        totals.searches[0].json(),
        totals.searches[1].json(),
        arguments
            .opponent_simulations
            .unwrap_or(arguments.simulations),
        arguments.coarse_pool,
        serde_json::Value::from(arguments.search_options.as_str()),
        serde_json::Value::from(
            arguments
                .opponent_search_options
                .as_deref()
                .unwrap_or(&arguments.search_options),
        ),
        totals.plies as f64 / games as f64,
        elapsed,
        candidate_metrics.requests,
        candidate_metrics.batches,
        candidate_metrics.encoding_nanoseconds as f64 / 1e9,
        candidate_metrics.queue_nanoseconds as f64 / 1e9,
        candidate_metrics.inference_nanoseconds as f64 / 1e9,
        candidate_metrics.failures,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::{
        Arguments, opponent_raster_kind, search_config, validate_arguments, wilson_interval,
    };
    use vgo_raster::RasterKind;

    #[test]
    fn opponent_layouts_default_broadcast_or_go_one_per_opponent() {
        let parse = |extra: &[&str]| {
            let mut words = vec![
                "vgo-arena",
                "--candidate",
                "c.onnx",
                "--candidate-raster-kind",
                "compact-safe",
                "--opponent",
                "a.onnx",
                "--opponent",
                "b.onnx",
            ];
            words.extend_from_slice(extra);
            Arguments::try_parse_from(words).expect("parses")
        };
        let none = parse(&[]);
        assert!(validate_arguments(&none).is_ok());
        assert_eq!(opponent_raster_kind(&none, 1), RasterKind::CompactSafe);
        let one = parse(&["--opponent-raster-kind", "compact-radius"]);
        assert!(validate_arguments(&one).is_ok());
        assert_eq!(opponent_raster_kind(&one, 1), RasterKind::CompactRadius);
        let each = parse(&[
            "--opponent-raster-kind",
            "compact-radius",
            "--opponent-raster-kind",
            "compact-safe",
        ]);
        assert!(validate_arguments(&each).is_ok());
        assert_eq!(opponent_raster_kind(&each, 0), RasterKind::CompactRadius);
        assert_eq!(opponent_raster_kind(&each, 1), RasterKind::CompactSafe);
        let mut three = parse(&[
            "--opponent-raster-kind",
            "compact-radius",
            "--opponent-raster-kind",
            "compact-safe",
        ]);
        three.opponent.push("c.onnx".into());
        assert!(validate_arguments(&three).is_err());
    }

    #[test]
    fn empty_arena_interval_is_uninformative() {
        assert_eq!(wilson_interval(0.0, 0), (0.0, 1.0));
    }

    #[test]
    fn coarse_pool_cli_defaults_to_legacy_and_accepts_an_override() {
        let default = Arguments::try_parse_from(["vgo-arena", "--candidate", "candidate.onnx"])
            .expect("default CLI parses");
        assert_eq!(default.coarse_pool, 0);

        let configured = Arguments::try_parse_from([
            "vgo-arena",
            "--candidate",
            "candidate.onnx",
            "--coarse-pool",
            "8",
        ])
        .expect("coarse sampling options parse");
        assert_eq!(configured.coarse_pool, 8);
    }

    #[test]
    fn coarse_sampling_is_applied_to_search_config() {
        let configured = search_config(19, 8, 1, 96, 2.0, 0.0, "");
        assert_eq!(configured.simulations, 19);
        assert_eq!(configured.coarse_pool, 8);
    }

    #[test]
    fn invalid_coarse_sampling_config_is_rejected_before_arena() {
        // The pool counts fine cells per coarse region on the placement grid,
        // which is now independent of the render resolution.
        let oversized_pool = Arguments::try_parse_from([
            "vgo-arena",
            "--candidate",
            "candidate.onnx",
            "--policy-resolution",
            "16",
            "--coarse-pool",
            "17",
        ])
        .expect("CLI syntax parses");
        assert_eq!(
            validate_arguments(&oversized_pool),
            Err("--coarse-pool must not exceed --policy-resolution")
        );

        // A pool larger than the raster but within the placement grid is fine:
        // the two resolutions are unrelated.
        let coarse_raster = Arguments::try_parse_from([
            "vgo-arena",
            "--candidate",
            "candidate.onnx",
            "--resolution",
            "16",
            "--policy-resolution",
            "32",
            "--coarse-pool",
            "17",
        ])
        .expect("CLI syntax parses");
        assert_eq!(validate_arguments(&coarse_raster), Ok(()));
    }

    #[test]
    fn invalid_radius_is_rejected_before_arena() {
        for radius in ["0", "0.5", "NaN"] {
            let arguments = Arguments::try_parse_from([
                "vgo-arena",
                "--candidate",
                "candidate.onnx",
                "--radius",
                radius,
            ])
            .expect("CLI syntax parses");
            assert_eq!(
                validate_arguments(&arguments),
                Err("--radius must be finite and between zero and one half")
            );
        }
    }
}
