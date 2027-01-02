#![cfg(not(target_arch = "wasm32"))]
//! The neural network of the offline AI, and an arena to compare two AI levels.
//!
//! `arena` (ignored, run by the `ai-arena` workflow) plays 2-player games between
//! `ARENA_A` and `ARENA_B`, given as `level:think_ms` (for example `neural:1250` and
//! `master:5000`: the app's times divided by 4). Seats alternate. Settings:
//! `ARENA_FIRST_SEED`, `ARENA_GAMES`, `ARENA_THREADS` (default: number of cores).
//! `ARENA_A_MODEL`, `ARENA_B_MODEL`: network files of the neural AIs (default: the
//! compiled-in one), to compare two networks. A level `neuralpK` is the neural AI whose
//! move network keeps the K best moves to simulate; `ARENA_A_POLICY`, `ARENA_B_POLICY`:
//! its move network files (default: the compiled-in one).

use server::ai_net::{PolicyNet, ValueNet};
use server::ai_offline::{Level, OfflineAi};
use server::game::{Game, GameState};
use server::game_setup::{GameSetupBuilder, setup_game};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

fn env<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn new_game(seed: u64) -> Game {
    // Spread game numbers over the seed space (nearby small seeds give alike setups).
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    setup_game(
        &GameSetupBuilder::new(2)
            .seed(format!("{:032}", z ^ (z >> 31)))
            .build(),
    )
}

#[test]
fn network_fits_the_position_encoding() {
    let game = new_game(1);
    let net = ValueNet::get(&game).expect(
        "the network was trained for another position encoding: train it again \
         (AI dataset and AI train workflows)",
    );
    let start = Instant::now();
    for p in 0..2 {
        let v = net.win_probability(&game, p);
        assert!(v > 0.0 && v < 1.0, "{v}");
        println!("player {p}: {v:.3}");
    }
    println!("2 evaluations in {:?}", start.elapsed());
}

/// Level, thinking time, and for `neuralpK` the number of moves the move network keeps.
fn parse(spec: &str) -> (Level, f64, Option<usize>) {
    let (level, ms) = spec.split_once(':').expect("level:think_ms");
    if let Some(k) = level.strip_prefix("neuralp") {
        return (
            Level::Neural,
            ms.parse().expect("think_ms"),
            Some(k.parse().expect("neuralpK")),
        );
    }
    if level == "neuralrules" || level == "neuralgreedy" {
        // The neural AI with simulations by simple rules (third value: 3000 or 3001).
        let v = if level == "neuralrules" { 3000 } else { 3001 };
        return (Level::Neural, ms.parse().expect("think_ms"), Some(v));
    }
    if level == "neuralw" {
        // The neural AI with more payments and recruitments (third value: 2000).
        return (Level::Neural, ms.parse().expect("think_ms"), Some(2000));
    }
    if let Some(w) = level.strip_prefix("plannerow") {
        // Same, and the opponent's answer is played before judging (fourth value: 1).
        return (
            Level::Planner,
            ms.parse().expect("think_ms"),
            Some(w.parse::<usize>().expect("plannerowN") + 1000),
        );
    }
    if let Some(w) = level.strip_prefix("plannerw") {
        // The planner with a beam at most `w` wide (third value: rounds).
        return (
            Level::Planner,
            ms.parse().expect("think_ms"),
            Some(w.parse().expect("plannerwN")),
        );
    }
    let level = match level {
        "medium" => Level::Medium,
        "hard" => Level::Hard,
        "expert" => Level::Expert,
        "master" => Level::Master,
        "neural" => Level::Neural,
        "planner" => Level::Planner,
        _ => panic!("unknown level {level}"),
    };
    (level, ms.parse().expect("think_ms"), None)
}

#[test]
#[ignore = "long: run by the ai-arena workflow"]
fn arena() {
    let a = parse(&env("ARENA_A", "neural:250".to_string()));
    let b = parse(&env("ARENA_B", "master:1000".to_string()));
    let first: u64 = env("ARENA_FIRST_SEED", 1);
    let games: u64 = env("ARENA_GAMES", 2);
    let threads: usize = env(
        "ARENA_THREADS",
        std::thread::available_parallelism().map_or(1, usize::from),
    );
    let model = |name: &str| {
        std::env::var(name)
            .ok()
            .filter(|p| !p.is_empty())
            .map(|path| {
                ValueNet::load(std::path::Path::new(&path), &new_game(1))
                    .unwrap_or_else(|| panic!("{name}: no network for this position encoding"))
            })
    };
    let (a_net, b_net) = (model("ARENA_A_MODEL"), model("ARENA_B_MODEL"));
    let policy = |name: &str| {
        std::env::var(name)
            .ok()
            .filter(|p| !p.is_empty())
            .map(|path| {
                PolicyNet::load(std::path::Path::new(&path), &new_game(1))
                    .unwrap_or_else(|| panic!("{name}: no move network for this position encoding"))
            })
    };
    let (a_policy, b_policy) = (policy("ARENA_A_POLICY"), policy("ARENA_B_POLICY"));
    std::panic::set_hook(Box::new(|_| {}));
    let next = AtomicU64::new(first);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                'games: loop {
                    let seed = next.fetch_add(1, Ordering::SeqCst);
                    if seed >= first + games {
                        break;
                    }
                    let a_seat = (seed % 2) as usize;
                    let mut game = new_game(seed);
                    let mut ais: Vec<OfflineAi> = (0..game.players.len())
                        .map(|p| {
                            let ((level, ms, keep), net, policy_net) = match p {
                                _ if p == a_seat => (a, a_net, a_policy),
                                0 | 1 => (b, b_net, b_policy),
                                _ => ((Level::Easy, 0.0, None), None, None),
                            };
                            let mut ai =
                                OfflineAi::new(p, level, u128::from(seed) * 10 + p as u128);
                            ai.search.think_ms = ms;
                            ai.value_net = net;
                            ai.policy_net = policy_net;
                            match (keep, level) {
                                (Some(2000), Level::Neural) => ai.search.wide = true,
                                (Some(3000), Level::Neural) => {
                                    ai.search.rollout = server::ai_offline::Rollout::Rules;
                                }
                                (Some(3001), Level::Neural) => {
                                    ai.search.rollout = server::ai_offline::Rollout::Greedy;
                                }
                                (Some(w), Level::Planner) => {
                                    ai.search.rounds = w % 1000;
                                    if w >= 1000 {
                                        ai.search.horizon = Some(1);
                                    }
                                }
                                (Some(k), _) => {
                                    ai.search.policy = true;
                                    ai.search.max_moves = k;
                                }
                                (None, _) => {}
                            }
                            ai
                        })
                        .collect();
                    let mut slowest = [Duration::ZERO; 2];
                    let mut moves = 0;
                    while !matches!(game.state, GameState::Finished) && moves < 20_000 {
                        let p = game.active_player();
                        let start = Instant::now();
                        let Some(action) = ais[p].next_action(&game) else {
                            println!("RESULT {seed} stuck");
                            continue 'games;
                        };
                        if p < 2 {
                            slowest[p] = slowest[p].max(start.elapsed());
                        }
                        let Ok(next) = server::board_history::execute(game, action, p) else {
                            println!("RESULT {seed} stuck");
                            continue 'games;
                        };
                        game = next;
                        moves += 1;
                    }
                    if moves >= 20_000 {
                        println!("RESULT {seed} stuck");
                        continue;
                    }
                    let score = |p: usize| game.players[p].victory_points(&game);
                    println!(
                        "RESULT {seed} {} {} {:.1} {:.1} {moves}",
                        score(a_seat),
                        score(1 - a_seat),
                        slowest[a_seat].as_secs_f64(),
                        slowest[1 - a_seat].as_secs_f64(),
                    );
                }
            });
        }
    });
    let _ = std::panic::take_hook();
}
