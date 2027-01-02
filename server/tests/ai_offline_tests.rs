#![cfg(not(target_arch = "wasm32"))]
use server::ai_offline::{Level, OfflineAi, Search, Weights};
use server::game::{CivSetupOption, GameOptions, GameState};
use server::game_setup::{GameSetupBuilder, setup_game};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Panics raised by the engine, with the name of the test thread that raised them.
static PANICS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

struct Result {
    moves: usize,
    scores: Vec<f32>,
    slowest: Duration,
}

/// Plays a complete game: every move must be legal and the game must end.
fn play(seed: u128, levels: &[Level]) -> Result {
    play_with(seed, levels, GameOptions::default())
}

fn play_with(seed: u128, levels: &[Level], options: GameOptions) -> Result {
    play_tuned(seed, levels, options, None)
}

fn play_tuned(
    seed: u128,
    levels: &[Level],
    options: GameOptions,
    hard_weights: Option<Weights>,
) -> Result {
    let players = levels.len();
    let mut game = setup_game(
        &GameSetupBuilder::new(players)
            .seed(format!("{seed:032}"))
            .options(options)
            .build(),
    );
    // Barbarians and pirates are extra players: they can have to answer events too.
    let mut ais: Vec<OfflineAi> = (0..game.players.len())
        .map(|p| {
            OfflineAi::new(
                p,
                *levels.get(p).unwrap_or(&Level::Easy),
                seed * 10 + p as u128,
            )
        })
        .collect();
    if let Some(w) = hard_weights {
        for ai in ais.iter_mut().filter(|ai| ai.level == Level::Hard) {
            ai.weights = w.clone();
        }
    }
    if let Some(ms) = std::env::var("EXPERT_MS").ok().and_then(|s| s.parse().ok()) {
        for ai in ais.iter_mut().filter(|ai| ai.level == Level::Expert) {
            ai.search.think_ms = ms;
        }
    }
    if let Some(search) = std::env::var("MASTER_SEARCH")
        .ok()
        .map(|s| parse_search(&s))
    {
        for ai in ais.iter_mut().filter(|ai| ai.level == Level::Master) {
            ai.search = search.clone();
        }
    }
    let mut moves = 0;
    let mut slowest = Duration::ZERO;
    while !matches!(game.state, GameState::Finished) {
        assert!(
            moves < 20_000,
            "game {seed} did not end after {moves} moves"
        );
        let p = game.active_player();
        let start = Instant::now();
        let action = ais[p]
            .next_action(&game)
            .unwrap_or_else(|| panic!("AI {p} found no legal action (seed {seed}, move {moves})"));
        slowest = slowest.max(start.elapsed());
        game = server::board_history::execute(game, action, p).expect("AI action must be legal");
        moves += 1;
    }
    if game.options.without_civilizations {
        for p in game.players.iter().filter(|p| p.is_human()) {
            assert!(
                p.special_advances.is_empty(),
                "special advance without civilizations"
            );
            assert!(
                p.recruited_leaders.is_empty(),
                "leader without civilizations"
            );
            assert!(
                p.available_leaders.is_empty(),
                "leader without civilizations"
            );
        }
    }
    let scores = game
        .players
        .iter()
        .take(players)
        .map(|pl| pl.victory_points(&game))
        .collect();
    Result {
        moves,
        scores,
        slowest,
    }
}

/// "think_ms,max_moves,rounds,horizon,common_seeds" (horizon 0: games played to the end).
fn parse_search(s: &str) -> Search {
    let v: Vec<f64> = s
        .split(',')
        .map(|x| x.trim().parse().expect("number"))
        .collect();
    Search {
        think_ms: v[0],
        max_moves: v[1] as usize,
        rounds: v[2] as usize,
        horizon: (v[3] > 0.0).then_some(v[3] as usize),
        common_seeds: v[4] > 0.0,
        judge: server::ai_offline::Judge::Strength,
        policy: false,
        wide: false,
        rollout: server::ai_offline::Rollout::Random,
    }
}

fn record_panics() {
    std::panic::set_hook(Box::new(|info| {
        let thread = std::thread::current()
            .name()
            .unwrap_or_default()
            .to_string();
        PANICS.lock().unwrap().push((thread, info.to_string()));
    }));
}

/// In the browser a Rust panic aborts the whole engine, so the AI must never propose an
/// action that makes the engine panic (natively, `OfflineAi` survives them with `catch_unwind`).
fn assert_no_panics() {
    let _ = std::panic::take_hook();
    let thread = std::thread::current()
        .name()
        .unwrap_or_default()
        .to_string();
    let panics = PANICS.lock().unwrap();
    let mut unique: Vec<&String> = panics
        .iter()
        .filter(|(t, _)| *t == thread)
        .map(|(_, p)| p)
        .collect();
    unique.sort();
    unique.dedup();
    assert!(
        unique.is_empty(),
        "{} engine panics:\n{}",
        unique.len(),
        unique
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn games() -> u128 {
    std::env::var("AI_GAMES")
        .ok()
        .and_then(|g| g.parse().ok())
        .unwrap_or(6)
}

#[test]
fn offline_ais_play_full_games_without_engine_panics() {
    record_panics();
    for seed in 1..=games() {
        let players = 2 + (seed as usize % 3);
        let level = [Level::Easy, Level::Medium, Level::Hard][seed as usize % 3];
        let r = play(seed, &vec![level; players]);
        println!(
            "seed {seed}, {players} x {level:?}: {} moves, scores {:?}, slowest move {:?}",
            r.moves, r.scores, r.slowest
        );
    }
    assert_no_panics();
}

/// The medium AI must clearly beat the easy one (seats alternate to cancel first-player bias).
#[test]
fn medium_ai_beats_easy_ai() {
    let mut medium_wins = 0;
    let n = games();
    for seed in 1..=n {
        let medium_seat = (seed % 2) as usize;
        let mut levels = vec![Level::Easy; 2];
        levels[medium_seat] = Level::Medium;
        let r = play(100 + seed, &levels);
        let medium = r.scores[medium_seat];
        let easy = r.scores[1 - medium_seat];
        println!("game {seed}: medium {medium} vs easy {easy}");
        if medium > easy {
            medium_wins += 1;
        }
    }
    println!("medium won {medium_wins}/{n}");
    assert!(
        medium_wins * 4 >= n * 3,
        "medium won only {medium_wins} of {n} games"
    );
}

/// The hard AI must beat the medium one most of the time: about 2 games in 3 over 70 test
/// games. Games are not fully deterministic, so this slow match is run on demand:
/// `cargo test --release --test ai_offline_tests hard -- --ignored --nocapture`.
/// Seats alternate to cancel first-player bias; games run in parallel.
/// `HARD_WEIGHTS` overrides its weights, to tune them.
#[test]
#[ignore = "slow, statistical: run on demand"]
fn hard_ai_beats_medium_ai() {
    let n = std::env::var("AI_GAMES")
        .ok()
        .and_then(|g| g.parse().ok())
        .unwrap_or(16);
    let weights = std::env::var("HARD_WEIGHTS")
        .ok()
        .map(|w| Weights::parse(&w).expect("12 comma separated weights"));
    let results = std::thread::scope(|scope| {
        let handles = (1..=n)
            .map(|seed| {
                let weights = weights.clone();
                scope.spawn(move || {
                    let hard_seat = (seed % 2) as usize;
                    let mut levels = vec![Level::Medium; 2];
                    levels[hard_seat] = Level::Hard;
                    let r = play_tuned(300 + seed, &levels, GameOptions::default(), weights);
                    (
                        seed,
                        r.scores[hard_seat],
                        r.scores[1 - hard_seat],
                        r.slowest,
                    )
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let mut hard_wins = 0;
    let mut margin = 0.0;
    for (seed, hard, medium, slowest) in &results {
        println!("game {seed}: hard {hard} vs medium {medium}, slowest move {slowest:?}");
        if hard > medium {
            hard_wins += 1;
        }
        margin += f64::from(hard - medium);
    }
    println!(
        "hard won {hard_wins}/{n}, average margin {:.1}",
        margin / n as f64
    );
    assert!(hard_wins * 2 > n, "hard won only {hard_wins} of {n} games");
}

/// Civilizations chosen by the players (the AIs pick one), and the base game without
/// civilization rules: complete games in both setups, with no engine panic.
#[test]
fn offline_ais_choose_civilizations_and_play_without_them() {
    record_panics();
    for seed in 1..=games() {
        let level = [Level::Easy, Level::Medium, Level::Hard][seed as usize % 3];
        let players = 2 + (seed as usize % 3);
        let choose = seed % 3 != 0;
        let without = seed % 2 == 1;
        let options = GameOptions {
            civilization: if choose {
                CivSetupOption::ChooseCivilization
            } else {
                CivSetupOption::Random
            },
            without_civilizations: without,
            ..GameOptions::default()
        };
        let r = play_with(200 + seed, &vec![level; players], options);
        println!(
            "seed {seed}, {players} x {level:?}, choose {choose}, without civilizations {without}: {} moves, scores {:?}",
            r.moves, r.scores
        );
    }
    assert_no_panics();
}

/// The expert AI must beat the hard one most of the time. Slow (several seconds per expert
/// move): run on demand, `EXPERT_MS` overrides its thinking time per decision.
#[test]
#[ignore = "slow, statistical: run on demand"]
fn expert_ai_beats_hard_ai() {
    let n: u128 = std::env::var("AI_GAMES")
        .ok()
        .and_then(|g| g.parse().ok())
        .unwrap_or(8);
    let results = std::thread::scope(|scope| {
        let handles = (1..=n)
            .map(|seed| {
                scope.spawn(move || {
                    let expert_seat = (seed % 2) as usize;
                    let mut levels = vec![Level::Hard; 2];
                    levels[expert_seat] = Level::Expert;
                    let r = play(500 + seed, &levels);
                    (
                        seed,
                        r.scores[expert_seat],
                        r.scores[1 - expert_seat],
                        r.slowest,
                    )
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let mut wins = 0;
    let mut margin = 0.0;
    for (seed, expert, hard, slowest) in &results {
        println!("game {seed}: expert {expert} vs hard {hard}, slowest move {slowest:?}");
        if expert > hard {
            wins += 1;
        }
        margin += f64::from(expert - hard);
    }
    println!(
        "expert won {wins}/{n}, average margin {:.1}",
        margin / n as f64
    );
    assert!(wins * 2 > n, "expert won only {wins} of {n} games");
}

/// Experiment: the original Monte Carlo AI (native threads) against the hard AI.
#[test]
#[ignore = "experiment"]
fn monte_carlo_vs_hard() {
    let n: u128 = std::env::var("AI_GAMES")
        .ok()
        .and_then(|g| g.parse().ok())
        .unwrap_or(2);
    let ms: u64 = std::env::var("MC_MS")
        .ok()
        .and_then(|g| g.parse().ok())
        .unwrap_or(1000);
    for seed in 1..=n {
        let mc_seat = (seed % 2) as usize;
        let mut game = setup_game(
            &GameSetupBuilder::new(2)
                .seed(format!(
                    "{:032}",
                    700 + seed
                        + std::env::var("SEED_OFFSET")
                            .ok()
                            .and_then(|s| s.parse::<u128>().ok())
                            .unwrap_or(0)
                ))
                .build(),
        );
        let mut mc = server::ai::AI::new(1.0, Duration::from_millis(ms), false, &game, mc_seat);
        let mut ais: Vec<OfflineAi> = (0..game.players.len())
            .map(|p| OfflineAi::new(p, Level::Hard, seed * 10 + p as u128))
            .collect();
        let mut slowest = Duration::ZERO;
        while !matches!(game.state, GameState::Finished) {
            let p = game.active_player();
            let start = Instant::now();
            let action = if p == mc_seat {
                mc.next_action(&game)
            } else {
                ais[p].next_action(&game).unwrap()
            };
            if p == mc_seat {
                slowest = slowest.max(start.elapsed());
            }
            game = server::board_history::execute(game, action, p).expect("legal");
        }
        let mcs = game.players[mc_seat].victory_points(&game);
        let hs = game.players[1 - mc_seat].victory_points(&game);
        println!("game {seed}: monte carlo {mcs} vs hard {hs}, slowest {slowest:?}");
    }
}

/// The master AI must beat the expert one most of the time. Very slow (20 s per master
/// decision): run on demand with shorter thinking times in the same ratio, for example
/// `EXPERT_MS=800 MASTER_SEARCH=2000,40,3,0,0` (see `parse_search`). `AI_SEED` shifts the
/// games, to play new ones.
#[test]
#[ignore = "slow, statistical: run on demand"]
fn master_ai_beats_expert_ai() {
    let n: u128 = std::env::var("AI_GAMES")
        .ok()
        .and_then(|g| g.parse().ok())
        .unwrap_or(4);
    let offset: u128 = std::env::var("AI_SEED")
        .ok()
        .and_then(|g| g.parse().ok())
        .unwrap_or(0);
    let results = std::thread::scope(|scope| {
        let handles = (1..=n)
            .map(|seed| {
                scope.spawn(move || {
                    let master_seat = (seed % 2) as usize;
                    let mut levels = vec![Level::Expert; 2];
                    levels[master_seat] = Level::Master;
                    let start = Instant::now();
                    let r = play(900 + offset + seed, &levels);
                    let line = format!(
                        "game {seed}: master {} vs expert {}, {} moves, slowest move {:?}, {:?}",
                        r.scores[master_seat],
                        r.scores[1 - master_seat],
                        r.moves,
                        r.slowest,
                        start.elapsed()
                    );
                    println!("{line}");
                    (r.scores[master_seat], r.scores[1 - master_seat])
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let wins = results.iter().filter(|(m, e)| m > e).count();
    let margin: f32 = results.iter().map(|(m, e)| m - e).sum();
    println!(
        "master won {wins}/{n}, average margin {:.1}",
        margin / n as f32
    );
    assert!(wins * 2 > n as usize, "master won only {wins} of {n} games");
}
