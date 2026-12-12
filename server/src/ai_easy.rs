//! "Easy" AI opponent for the offline web/Android app.
//!
//! Unlike [`crate::ai`] (Monte Carlo, native threads only), this AI is single threaded and
//! cheap enough to run in a browser worker on a phone. It reuses the rollout policy of the
//! Monte Carlo AI: the available actions from [`AiActions`], unit missions from
//! [`ActiveMissions`], and a weighted random choice between them. Every chosen action is
//! validated against the rules engine before it is returned, so the AI never submits an
//! illegal move: if a candidate is refused, the next one is tried.

use crate::action::{Action, ActionType};
use crate::ai_actions::AiActions;
use crate::ai_missions::ActiveMissions;
use crate::game::{Game, GameState};
use crate::movement::MovementAction;
use crate::playing_actions::{PlayingAction, PlayingActionType};
use crate::utils::{self, Rng};

/// Upper bound of candidate actions validated per decision, to keep each move fast.
const MAX_CANDIDATES: usize = 40;

pub struct EasyAi {
    pub player_index: usize,
    rng: Rng,
    actions: AiActions,
    missions: Option<ActiveMissions>,
}

impl EasyAi {
    #[must_use]
    pub fn new(player_index: usize, seed: u128) -> Self {
        let mut rng = Rng::from_seed(seed);
        rng.next_seed();
        EasyAi {
            player_index,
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
        candidates
            .into_iter()
            .find(|action| is_legal(game, action, player))
    }

    fn candidates(&mut self, game: &Game) -> Vec<Action> {
        let player = self.player_index;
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
        while !groups.is_empty() && ordered.len() < MAX_CANDIDATES {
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

fn is_legal(game: &Game, action: &Action, player: usize) -> bool {
    let game = game.clone();
    let action = action.clone();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        crate::board_history::execute(game, action, player).is_ok()
    }))
    .unwrap_or(false)
}

/// WebAssembly binding used by the offline app's AI worker.
#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::EasyAi;
    use crate::cache::Cache;
    use crate::game::{Game, GameContext};
    use crate::game_data::GameData;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(js_name = "EasyAi")]
    pub struct WasmEasyAi(EasyAi);

    #[wasm_bindgen(js_class = "EasyAi")]
    impl WasmEasyAi {
        /// `seed` should be random; it only drives the AI's own choices.
        #[wasm_bindgen(constructor)]
        #[must_use]
        pub fn new(player: usize, seed: f64) -> WasmEasyAi {
            console_error_panic_hook::set_once();
            WasmEasyAi(EasyAi::new(player, seed as u128))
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
