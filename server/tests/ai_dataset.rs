#![cfg(not(target_arch = "wasm32"))]
//! Training data for a position judging network (see `IA-DEEP-LEARNING.md`).
//!
//! `generate_dataset` (ignored, run by the `ai-dataset` workflow) plays offline AI games and
//! records positions encoded by [`server::ai_features`], with the outcome of the game.
//!
//! Settings (environment variables):
//! - `DATASET_OUT`: output folder (default `target/ai-dataset`).
//! - `DATASET_FIRST_SEED`, `DATASET_GAMES`: games played (seeds `first..first+games`).
//! - `DATASET_THREADS`: games played at the same time (default: number of cores).
//! - `DATASET_SAMPLE_RATE`: probability that a position is recorded (default 0.08, about 15
//!   positions per game).
//! - `DATASET_EXPERT_MS`: thinking time of the "difficile" and neural AIs per decision
//!   (default 400).
//! - `DATASET_MATCHUPS`: games played, for example `neural-neural,neural-difficile`
//!   (levels: facile, moyen, difficile, neural; default: [`MATCHUPS`]).
//! - `DATASET_MODEL`: network file of the neural AI (default: the compiled-in one).
//! - `DATASET_POLICY_RATE`: probability that a decision of a neural AI is recorded in
//!   `policy.bin` (default 0: none), to train the move network.
//! - `DATASET_HAND`: `1` to also record the player's own hand
//!   ([`server::ai_features::encode_with_hand`]).
//! - `DATASET_MAX_MINUTES`: no new game is started after this time.
//!
//! Output:
//! - `features.txt`: the name of every feature, one per line.
//! - `positions.bin`: one row of `features.txt` bytes per recorded position and player.
//! - `positions.csv`: one line per row of `positions.bin`, same order: the game, the move,
//!   whose point of view, the outcome for that player (1 win, 0.5 draw, 0 loss), the final
//!   points difference with the best opponent, and the current evaluation of the "très
//!   difficile" AI (`strength` difference), to compare a network with.
//! - `games.csv`: one line per game.
//! - `policy.bin`: recorded decisions, little endian: u32 game, u16 move index, u8
//!   player, u16 moves, u16 chosen, then the position (u16 count, then u16 index + u8
//!   value pairs), then for each move the number of values it changes (u16), then for
//!   each move those values (u16 index + i16 difference pairs).

use server::ai_features::{encode, encode_with_hand, feature_names, feature_names_with_hand};
use server::ai_net::ValueNet;
use server::ai_offline::{DecisionTrace, Level, OfflineAi, strength};
use server::game::{Game, GameOptions, GameState};
use server::game_setup::{GameSetupBuilder, setup_game};
use server::utils::Rng;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// The app's levels used for data: "facile", "moyen" and "difficile" (with less time).
/// "Très difficile" is too slow to generate many games.
const MATCHUPS: [(Level, Level); 6] = [
    (Level::Medium, Level::Medium),
    (Level::Medium, Level::Hard),
    (Level::Hard, Level::Hard),
    (Level::Expert, Level::Medium),
    (Level::Expert, Level::Hard),
    (Level::Expert, Level::Expert),
];

fn parse_level(name: &str) -> Level {
    match name {
        "facile" => Level::Medium,
        "moyen" => Level::Hard,
        "difficile" => Level::Expert,
        "tres_difficile" => Level::Master,
        "neural" | "neuronal" => Level::Neural,
        "planificateur" => Level::Planner,
        _ => panic!("unknown level {name}"),
    }
}

fn matchups() -> Vec<(Level, Level)> {
    std::env::var("DATASET_MATCHUPS").map_or_else(
        |_| MATCHUPS.to_vec(),
        |m| {
            m.split(',')
                .map(|pair| {
                    let (a, b) = pair.trim().split_once('-').expect("level-level");
                    (parse_level(a), parse_level(b))
                })
                .collect()
        },
    )
}

fn level_name(level: Level) -> &'static str {
    match level {
        Level::Easy => "aleatoire",
        Level::Medium => "facile",
        Level::Hard => "moyen",
        Level::Expert => "difficile",
        Level::Master => "tres_difficile",
        Level::Neural => "neuronal",
        Level::Planner => "planificateur",
    }
}

fn with_hand() -> bool {
    std::env::var("DATASET_HAND").is_ok_and(|v| v == "1")
}

fn env<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

struct Sample {
    mv: usize,
    age: u32,
    round: u32,
    player: usize,
    features: Vec<u8>,
    strength_diff: f64,
}

struct Record {
    seed: u64,
    levels: [Level; 2],
    without_civilizations: bool,
    civilizations: Vec<String>,
    scores: Vec<f32>,
    moves: usize,
    seconds: f64,
    samples: Vec<Sample>,
    /// Recorded decisions: (move index, player, decision).
    decisions: Vec<(usize, usize, DecisionTrace)>,
}

/// Strength of `player` minus the best other human's: what "très difficile" maximizes.
fn strength_diff(game: &Game, player: usize) -> f64 {
    let best = game
        .players
        .iter()
        .filter(|o| o.index != player && o.is_human())
        .map(|o| strength(game, o.index))
        .fold(f64::MIN, f64::max);
    strength(game, player) - best
}

/// Spreads game numbers over the seed space: the engine's random choices for nearby small
/// seeds are alike (the first player was always given the same civilization).
fn mix(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn new_game(seed: u64, without_civilizations: bool) -> Game {
    setup_game(
        &GameSetupBuilder::new(2)
            .seed(format!("{:032}", mix(seed)))
            .options(GameOptions {
                without_civilizations,
                ..GameOptions::default()
            })
            .build(),
    )
}

/// Plays one 2-player game; `None` if an AI got stuck (the game is then left out).
fn play_game(
    seed: u64,
    sample_rate: f64,
    expert_ms: f64,
    matchups: &[(Level, Level)],
    net: Option<&'static ValueNet>,
    policy_rate: f64,
) -> Option<Record> {
    let start = Instant::now();
    let (a, b) = matchups[(seed % matchups.len() as u64) as usize];
    // Seats alternate, so that each level plays first as often as second.
    let levels = if (seed / matchups.len() as u64).is_multiple_of(2) {
        [a, b]
    } else {
        [b, a]
    };
    // A quarter of the games without the civilization rules (an option of the app), by
    // blocks of 12 games so that each block has every matchup in both seat orders.
    let without_civilizations = (seed / 12) % 4 == 3;
    let mut game = new_game(seed, without_civilizations);
    let mut ais: Vec<OfflineAi> = (0..game.players.len())
        .map(|p| {
            let level = *levels.get(p).unwrap_or(&Level::Easy);
            let mut ai = OfflineAi::new(p, level, u128::from(seed) * 10 + p as u128);
            ai.search.think_ms = expert_ms;
            ai.value_net = net;
            if level == Level::Neural && policy_rate > 0.0 {
                ai.trace = Some(Vec::new());
            }
            ai
        })
        .collect();
    let mut rng = Rng::from_seed(u128::from(seed) * 7919 + 13);
    let mut samples = Vec::new();
    let mut decisions = Vec::new();
    let mut moves = 0;
    while !matches!(game.state, GameState::Finished) {
        if moves >= 20_000 {
            return None;
        }
        let p = game.active_player();
        if game.state != GameState::ChooseCivilization
            && game.players[p].is_human()
            && rng.gen_bool(sample_rate)
        {
            for player in game.players.iter().filter(|pl| pl.is_human()) {
                samples.push(Sample {
                    mv: moves,
                    age: game.age,
                    round: game.round,
                    player: player.index,
                    features: if with_hand() {
                        encode_with_hand(&game, player.index)
                    } else {
                        encode(&game, player.index)
                    },
                    strength_diff: strength_diff(&game, player.index),
                });
            }
        }
        let action = ais[p].next_action(&game)?;
        if let Some(trace) = &mut ais[p].trace {
            for d in trace.drain(..) {
                if rng.gen_bool(policy_rate) {
                    decisions.push((moves, p, d));
                }
            }
        }
        game = server::board_history::execute(game, action, p).ok()?;
        moves += 1;
    }
    let humans: Vec<usize> = (0..game.players.len())
        .filter(|&i| game.players[i].is_human())
        .collect();
    Some(Record {
        decisions,
        seed,
        levels,
        without_civilizations,
        civilizations: humans
            .iter()
            .map(|&i| game.players[i].civilization.name.clone())
            .collect(),
        scores: humans
            .iter()
            .map(|&i| game.players[i].victory_points(&game))
            .collect(),
        moves,
        seconds: start.elapsed().as_secs_f64(),
        samples,
    })
}

struct Output {
    policy: File,
    positions: File,
    positions_csv: File,
    games_csv: File,
}

fn open(path: &PathBuf, header: Option<&str>) -> File {
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("output file");
    if let Some(h) = header
        && f.metadata().expect("metadata").len() == 0
    {
        writeln!(f, "{h}").expect("write");
    }
    f
}

fn write_record(out: &mut Output, r: &Record) {
    let mut bin = Vec::new();
    for (mv, player, d) in &r.decisions {
        bin.extend((r.seed as u32).to_le_bytes());
        bin.extend((*mv as u16).to_le_bytes());
        bin.push(*player as u8);
        bin.extend((d.deltas.len() as u16).to_le_bytes());
        bin.extend((d.chosen as u16).to_le_bytes());
        let nonzero: Vec<(usize, u8)> = d
            .before
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0)
            .map(|(i, v)| (i, *v))
            .collect();
        bin.extend((nonzero.len() as u16).to_le_bytes());
        for (i, v) in nonzero {
            bin.extend((i as u16).to_le_bytes());
            bin.push(v);
        }
        for delta in &d.deltas {
            bin.extend((delta.len() as u16).to_le_bytes());
        }
        for delta in &d.deltas {
            for (i, v) in delta {
                bin.extend(i.to_le_bytes());
                bin.extend(v.to_le_bytes());
            }
        }
    }
    out.policy.write_all(&bin).expect("write");
    let mut csv = String::new();
    for s in &r.samples {
        let me = r.scores[s.player];
        let best = r
            .scores
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != s.player)
            .map(|(_, v)| *v)
            .fold(f32::MIN, f32::max);
        let outcome = if me > best {
            1.0
        } else if me < best {
            0.0
        } else {
            0.5
        };
        writeln!(
            csv,
            "{},{},{},{},{},{},{},{},{},{},{:.3}",
            r.seed,
            s.mv,
            s.age,
            s.round,
            s.player,
            level_name(r.levels[s.player]),
            level_name(r.levels[1 - s.player]),
            r.civilizations[s.player],
            outcome,
            me - best,
            s.strength_diff
        )
        .expect("format");
        out.positions.write_all(&s.features).expect("write");
    }
    out.positions_csv.write_all(csv.as_bytes()).expect("write");
    writeln!(
        out.games_csv,
        "{},{},{},{},{},{},{},{},{},{:.1}",
        r.seed,
        level_name(r.levels[0]),
        level_name(r.levels[1]),
        r.civilizations[0],
        r.civilizations[1],
        r.without_civilizations,
        r.scores[0],
        r.scores[1],
        r.moves,
        r.seconds
    )
    .expect("write");
}

#[test]
#[ignore = "long: generates training data (see the ai-dataset workflow)"]
fn generate_dataset() {
    let dir = PathBuf::from(env("DATASET_OUT", "target/ai-dataset".to_string()));
    std::fs::create_dir_all(&dir).expect("output folder");
    let first: u64 = env("DATASET_FIRST_SEED", 1);
    let games: u64 = env("DATASET_GAMES", 4);
    let threads: usize = env(
        "DATASET_THREADS",
        std::thread::available_parallelism().map_or(1, usize::from),
    );
    let sample_rate: f64 = env("DATASET_SAMPLE_RATE", 0.08);
    let policy_rate: f64 = env("DATASET_POLICY_RATE", 0.0);
    let expert_ms: f64 = env("DATASET_EXPERT_MS", 400.0);
    let max_minutes: f64 = env("DATASET_MAX_MINUTES", f64::INFINITY);

    let names = if with_hand() {
        feature_names_with_hand(&new_game(first, false))
    } else {
        feature_names(&new_game(first, false))
    };
    let matchups = matchups();
    let net = std::env::var("DATASET_MODEL").ok().map(|path| {
        ValueNet::load(std::path::Path::new(&path), &new_game(first, false))
            .expect("DATASET_MODEL: a network for this position encoding")
    });
    std::fs::write(dir.join("features.txt"), names.join("\n") + "\n").expect("write");
    let output = Mutex::new(Output {
        positions: open(&dir.join("positions.bin"), None),
        policy: open(&dir.join("policy.bin"), None),
        positions_csv: open(
            &dir.join("positions.csv"),
            Some(
                "game,move,age,round,player,level,opp_level,civilization,outcome,vp_diff,strength_diff",
            ),
        ),
        games_csv: open(
            &dir.join("games.csv"),
            Some(
                "game,level0,level1,civilization0,civilization1,without_civilizations,score0,score1,moves,seconds",
            ),
        ),
    });
    // Engine panics are survived by the AI (and a stuck game is left out): keep logs short.
    std::panic::set_hook(Box::new(|_| {}));
    let next = AtomicU64::new(first);
    let (done, failed) = (AtomicU64::new(0), AtomicU64::new(0));
    let start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    if start.elapsed().as_secs_f64() / 60.0 > max_minutes {
                        break;
                    }
                    let seed = next.fetch_add(1, Ordering::SeqCst);
                    if seed >= first + games {
                        break;
                    }
                    let record = std::panic::catch_unwind(|| {
                        play_game(seed, sample_rate, expert_ms, &matchups, net, policy_rate)
                    })
                    .ok()
                    .flatten();
                    match record {
                        Some(r) => {
                            let names_len = names.len();
                            assert!(r.samples.iter().all(|s| s.features.len() == names_len));
                            write_record(&mut output.lock().expect("lock"), &r);
                            let n = done.fetch_add(1, Ordering::SeqCst) + 1;
                            println!(
                                "game {seed} ({} vs {}): {} moves, {:?}, {} positions, {:.0} s, {n} done",
                                level_name(r.levels[0]),
                                level_name(r.levels[1]),
                                r.moves,
                                r.scores,
                                r.samples.len(),
                                r.seconds
                            );
                        }
                        None => {
                            failed.fetch_add(1, Ordering::SeqCst);
                            println!("game {seed}: left out (an AI got stuck)");
                        }
                    }
                }
            });
        }
    });
    let _ = std::panic::take_hook();
    println!(
        "{} games, {} left out, {:.0} s, {} features",
        done.load(Ordering::SeqCst),
        failed.load(Ordering::SeqCst),
        start.elapsed().as_secs_f64(),
        names.len()
    );
    assert!(done.load(Ordering::SeqCst) > 0, "no game finished");
}

/// The encoding has a fixed length, named values, and changes only on purpose: a new
/// advance, wonder or civilization changes the count, and a trained network must then be
/// trained again (update `EXPECTED_FEATURES`).
/// Games get varied civilizations (the engine draws them from the game seed).
#[test]
fn dataset_games_have_varied_civilizations() {
    let civs: std::collections::HashSet<String> = (1..=8)
        .map(|seed| new_game(seed, false).players[0].civilization.name.clone())
        .collect();
    assert!(civs.len() >= 4, "{civs:?}");
}

#[test]
fn position_encoding_is_stable() {
    const EXPECTED_FEATURES: usize = 2999;
    let mut game = new_game(3, false);
    let names = feature_names(&game);
    let mut unique = names.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), names.len(), "feature names must be unique");
    let hand_names = feature_names_with_hand(&game);
    let mut unique = hand_names.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(
        unique.len(),
        hand_names.len(),
        "feature names must be unique"
    );
    assert_eq!(hand_names[..names.len()], names[..], "the hand comes after");
    let mut ais: Vec<OfflineAi> = (0..game.players.len())
        .map(|p| OfflineAi::new(p, Level::Easy, 30 + p as u128))
        .collect();
    let mut moves = 0;
    while !matches!(game.state, GameState::Finished) && moves < 400 {
        let p = game.active_player();
        for player in game.players.iter().filter(|pl| pl.is_human()) {
            let v = encode(&game, player.index);
            assert_eq!(v.len(), names.len());
            let v = encode_with_hand(&game, player.index);
            assert_eq!(v.len(), hand_names.len());
        }
        let action = ais[p].next_action(&game).expect("action");
        game = server::board_history::execute(game, action, p).expect("legal");
        moves += 1;
    }
    let v = encode(&game, 0);
    assert!(v.iter().any(|&x| x > 0));
    // The 2-player map fits in the grid.
    let outside = names
        .iter()
        .position(|n| n == "tiles outside grid")
        .expect("feature");
    assert_eq!(v[outside], 0, "2-player map outside the grid");
    assert_eq!(names.len(), EXPECTED_FEATURES, "feature count changed");
}
