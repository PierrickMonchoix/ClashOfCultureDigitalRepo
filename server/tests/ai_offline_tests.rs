#![cfg(not(target_arch = "wasm32"))]
use server::ai_offline::{Level, OfflineAi};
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
        let level = if seed % 2 == 0 {
            Level::Easy
        } else {
            Level::Medium
        };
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

/// Civilizations chosen by the players (the AIs pick one), and the base game without
/// civilization rules: complete games in both setups, with no engine panic.
#[test]
fn offline_ais_choose_civilizations_and_play_without_them() {
    record_panics();
    for seed in 1..=games() {
        let level = if seed % 2 == 0 {
            Level::Easy
        } else {
            Level::Medium
        };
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
