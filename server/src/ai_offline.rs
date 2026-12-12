//! AI opponents for the offline web/Android app.
//!
//! Unlike [`crate::ai`] (Monte Carlo, native threads only), these AIs are single threaded and
//! cheap enough to run in a browser worker on a phone. Both reuse the move generation of the
//! Monte Carlo AI: the available actions from [`AiActions`] and unit missions from
//! [`ActiveMissions`]. Every move is checked by the rules engine before it is returned, so the
//! AI never submits an illegal move.
//!
//! - [`Level::Easy`] picks a random legal move (the Monte Carlo rollout policy).
//! - [`Level::Medium`] plays each candidate move on a copy of the game and keeps the one
//!   leading to the best position, according to [`evaluate`].

use crate::action::{Action, ActionType};
use crate::ai_actions::AiActions;
use crate::ai_missions::ActiveMissions;
use crate::city::MoodState;
use crate::game::{Game, GameState};
use crate::movement::MovementAction;
use crate::playing_actions::{PlayingAction, PlayingActionType};
use crate::utils::{self, Rng};

/// Upper bound of candidate moves checked per decision, to keep each move fast.
const MAX_CANDIDATES_EASY: usize = 40;
const MAX_CANDIDATES_MEDIUM: usize = 80;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Easy,
    Medium,
}

pub struct OfflineAi {
    pub player_index: usize,
    pub level: Level,
    rng: Rng,
    actions: AiActions,
    missions: Option<ActiveMissions>,
}

impl OfflineAi {
    #[must_use]
    pub fn new(player_index: usize, level: Level, seed: u128) -> Self {
        let mut rng = Rng::from_seed(seed);
        rng.next_seed();
        OfflineAi {
            player_index,
            level,
            rng,
            actions: AiActions::new(),
            missions: None,
        }
    }

    /// Returns a legal action for the AI player, or `None` if the AI cannot act now
    /// (another player is active, or the game is finished).
    pub fn next_action(&mut self, game: &Game) -> Option<Action> {
        if matches!(game.state, GameState::Finished) || game.active_player() != self.player_index {
            return None;
        }
        let player = self.player_index;
        let candidates = self.candidates(game);
        match self.level {
            Level::Easy => candidates
                .into_iter()
                .find(|action| play(game, action, player).is_some()),
            Level::Medium => {
                let mut best: Option<(f64, Action)> = None;
                for action in candidates {
                    let Some(after) = play(game, &action, player) else {
                        continue;
                    };
                    let mut score = evaluate(&after, player) + self.movement_bonus(&action);
                    // A little noise breaks ties, so the AI does not always play the same way.
                    score += self.rng.range(0, 1000) as f64 / 4000.0;
                    if best.as_ref().is_none_or(|(s, _)| score > *s) {
                        best = Some((score, action));
                    }
                }
                best.map(|(_, action)| action)
            }
        }
    }

    /// Unit moves rarely change the position by themselves: follow the missions' priorities.
    fn movement_bonus(&self, action: &Action) -> f64 {
        let Action::Movement(movement) = action else {
            return 0.0;
        };
        self.missions
            .as_ref()
            .and_then(|m| {
                m.missions
                    .iter()
                    .find(|mission| mission.next_action.as_ref() == Some(movement))
            })
            .map_or(0.0, |_| 0.8)
    }

    fn candidates(&mut self, game: &Game) -> Vec<Action> {
        let player = self.player_index;
        if game.state == GameState::ChooseCivilization {
            // Any civilization still free, in random order.
            let mut free = game
                .cache
                .get_civilizations()
                .iter()
                .filter(|c| c.is_used(game).is_none())
                .map(|c| Action::ChooseCivilization(c.name.clone()))
                .collect::<Vec<_>>();
            let mut ordered = Vec::new();
            while !free.is_empty() {
                let i = self.rng.range(0, free.len());
                ordered.push(free.swap_remove(i));
            }
            return ordered;
        }
        let can_move = PlayingActionType::MoveUnits
            .is_available(game, player)
            .is_ok();
        if can_move {
            match &mut self.missions {
                Some(m) => m.update(game, &mut self.rng, None),
                None => {
                    self.missions = Some(ActiveMissions::new(game, player, &mut self.rng, None));
                }
            }
        }

        let mut groups: Vec<(ActionType, Vec<Action>)> =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.actions.get_available_actions(game)
            }))
            .unwrap_or_default();
        if can_move && let Some(missions) = &self.missions {
            let moves = missions
                .missions
                .iter()
                .filter_map(|m| m.next_action.clone())
                .map(Action::Movement)
                .collect::<Vec<_>>();
            if !moves.is_empty() {
                groups.push((ActionType::Movement, moves));
            }
        }
        groups.retain(|(_, a)| !a.is_empty());

        // Pick a group, then an action, uniformly at random (like the Monte Carlo rollouts).
        // The remaining actions follow in random order as fallbacks.
        let mut ordered = Vec::new();
        let max = match self.level {
            Level::Easy => MAX_CANDIDATES_EASY,
            Level::Medium => MAX_CANDIDATES_MEDIUM,
        };
        while !groups.is_empty() && ordered.len() < max {
            let weights = vec![1.0; groups.len()];
            let g = utils::weighted_random_selection(&weights, &mut self.rng);
            let actions = &mut groups[g].1;
            let weights = vec![1.0; actions.len()];
            let a = utils::weighted_random_selection(&weights, &mut self.rng);
            ordered.push(actions.swap_remove(a));
            if actions.is_empty() {
                groups.swap_remove(g);
            }
        }
        ordered.extend(forced_actions(game));
        ordered
    }
}

/// How good the position is for `player`: victory points first, then what produces them
/// (cities, their size and mood, units, advances and resources), minus the best opponent's
/// points.
#[must_use]
pub fn evaluate(game: &Game, player: usize) -> f64 {
    let p = &game.players[player];
    let mut score = f64::from(p.victory_points(game)) * 10.0;
    for city in &p.cities {
        score += 4.0 + city.size() as f64 * 1.5;
        score += match city.mood_state {
            MoodState::Happy => 1.0,
            MoodState::Neutral => 0.0,
            MoodState::Angry => -2.0,
        };
    }
    for unit in &p.units {
        score += if unit.is_settler() { 1.5 } else { 1.0 };
    }
    score += p.advances.len() as f64;
    let r = &p.resources;
    score += f64::from(r.food + r.wood + r.ore + r.ideas) * 0.4
        + f64::from(r.gold) * 0.5
        + f64::from(r.mood_tokens + r.culture_tokens) * 0.6;
    let best_opponent = game
        .players
        .iter()
        .filter(|o| o.index != player && o.is_human())
        .map(|o| f64::from(o.victory_points(game)))
        .fold(0.0, f64::max);
    score - best_opponent * 3.0
}

fn forced_actions(game: &Game) -> Vec<Action> {
    if matches!(game.state, GameState::Movement(_)) {
        vec![
            Action::Movement(MovementAction::Stop),
            Action::Playing(PlayingAction::EndTurn),
        ]
    } else {
        vec![
            Action::Playing(PlayingAction::EndTurn),
            Action::Movement(MovementAction::Stop),
        ]
    }
}

/// Plays `action` on a copy of the game; `None` if the engine refuses it.
fn play(game: &Game, action: &Action, player: usize) -> Option<Game> {
    let game = game.clone();
    let action = action.clone();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        crate::board_history::execute(game, action, player).ok()
    }))
    .unwrap_or(None)
}

/// WebAssembly binding used by the offline app's AI worker.
#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::{Level, OfflineAi};
    use crate::cache::Cache;
    use crate::game::{Game, GameContext};
    use crate::game_data::GameData;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(js_name = "OfflineAi")]
    pub struct WasmOfflineAi(OfflineAi);

    #[wasm_bindgen(js_class = "OfflineAi")]
    impl WasmOfflineAi {
        /// `level` is "easy" or "medium". `seed` should be random; it only drives the AI's
        /// own choices.
        #[wasm_bindgen(constructor)]
        #[must_use]
        pub fn new(player: usize, level: &str, seed: f64) -> WasmOfflineAi {
            console_error_panic_hook::set_once();
            let level = match level {
                "easy" => Level::Easy,
                "medium" => Level::Medium,
                // Not player-facing: only the app's own code chooses the level.
                _ => panic!("Unknown AI level: {level}"),
            };
            WasmOfflineAi(OfflineAi::new(player, level, seed as u128))
        }

        /// Returns the AI's next move as JSON (the format `tryMove` accepts), or `undefined`
        /// when it is not this AI's turn.
        #[wasm_bindgen(js_name = "nextMove")]
        pub fn next_move(&mut self, data: String) -> Result<Option<String>, JsValue> {
            let game_data: GameData =
                serde_json::from_str(&data).map_err(|e| JsValue::from_str(&e.to_string()))?;
            let cache = Cache::new(&game_data.options);
            let game = Game::from_data(game_data, cache, GameContext::Play);
            Ok(self
                .0
                .next_action(&game)
                .map(|a| serde_json::to_string(&a).expect("action should serialize")))
        }
    }
}
