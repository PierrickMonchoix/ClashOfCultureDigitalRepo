#![cfg(not(target_arch = "wasm32"))]
use server::ai_easy::EasyAi;
use server::game::GameState;
use server::game_setup::{GameSetupBuilder, setup_game};
use std::sync::Mutex;

static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Plays a complete game between easy AIs: every move must be legal and the game must end.
fn play(seed: u128, players: usize) -> (usize, Vec<f32>) {
    let mut game = setup_game(
        &GameSetupBuilder::new(players)
            .seed(format!("{seed:032}"))
            .build(),
    );
    let mut ais: Vec<EasyAi> = (0..players)
        .map(|p| EasyAi::new(p, seed * 10 + p as u128))
        .collect();
    let mut moves = 0;
    while !matches!(game.state, GameState::Finished) {
        assert!(
            moves < 20_000,
            "game {seed} did not end after {moves} moves"
        );
        let p = game.active_player();
        let action = ais[p]
            .next_action(&game)
            .unwrap_or_else(|| panic!("AI {p} found no legal action (seed {seed}, move {moves})"));
        game = server::board_history::execute(game, action, p).expect("AI action must be legal");
        moves += 1;
    }
    let scores = game
        .players
        .iter()
        .take(players)
        .map(|pl| pl.victory_points(&game))
        .collect();
    (moves, scores)
}

/// In the browser a Rust panic aborts the whole engine, so the AI must never propose an
/// action that makes the engine panic (natively, `EasyAi` survives them with `catch_unwind`).
#[test]
fn easy_ai_plays_full_games_without_engine_panics() {
    std::panic::set_hook(Box::new(|info| {
        PANICS.lock().unwrap().push(info.to_string());
    }));
    let games: u128 = std::env::var("AI_GAMES")
        .ok()
        .and_then(|g| g.parse().ok())
        .unwrap_or(6);
    for seed in 1..=games {
        let players = 2 + (seed as usize % 3);
        let (moves, scores) = play(seed, players);
        println!("seed {seed}, {players} players: {moves} moves, scores {scores:?}");
    }
    let _ = std::panic::take_hook();
    let panics = PANICS.lock().unwrap();
    let mut unique: Vec<&String> = panics.iter().collect();
    unique.sort();
    unique.dedup();
    assert!(
        unique.is_empty(),
        "{} engine panics:\n{}",
        panics.len(),
        unique
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}
