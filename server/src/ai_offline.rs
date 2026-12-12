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
//! - [`Level::Hard`] looks further: for the most promising moves, it plays the rest of its
//!   turn on a copy of the game (with the medium AI's choices) and keeps the move whose turn
//!   ends in the best position.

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
    Hard,
}

/// Hard AI: moves explored to the end of the turn, and moves played in each exploration.
const HARD_BRANCHES: usize = 4;
const HARD_TURN_DEPTH: usize = 6;
const MAX_CANDIDATES_LOOKAHEAD: usize = 20;

pub struct OfflineAi {
    pub player_index: usize,
    pub level: Level,
    /// Overrides the number of candidate moves (lookahead uses fewer).
    max_candidates: Option<usize>,
    /// Position weights of the hard AI.
    pub weights: Weights,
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
            max_candidates: None,
            weights: Weights::MEDIUM,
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
            Level::Medium => self
                .scored_moves(game, candidates)
                .into_iter()
                .next()
                .map(|(_, action, _)| action),
            Level::Hard => {
                let moves = self.scored_moves(game, candidates);
                let mut best: Option<(f64, Action)> = None;
                for (_, action, after) in moves.into_iter().take(HARD_BRANCHES) {
                    let end = self.play_rest_of_turn(after);
                    let score =
                        evaluate_with(&end, player, &self.weights) + self.movement_bonus(&action);
                    if best.as_ref().is_none_or(|(s, _)| score > *s) {
                        best = Some((score, action));
                    }
                }
                best.map(|(_, action)| action)
            }
        }
    }

    /// Legal moves with the position they lead to, best first.
    fn scored_moves(&mut self, game: &Game, candidates: Vec<Action>) -> Vec<(f64, Action, Game)> {
        let player = self.player_index;
        let mut moves = Vec::new();
        for action in candidates {
            let Some(after) = play(game, &action, player) else {
                continue;
            };
            let mut score = evaluate(&after, player) + self.movement_bonus(&action);
            // A little noise breaks ties, so the AI does not always play the same way.
            score += self.rng.range(0, 1000) as f64 / 4000.0;
            moves.push((score, action, after));
        }
        moves.sort_by(|a, b| b.0.total_cmp(&a.0));
        moves
    }

    /// Continues the AI's turn on a copy of the game with the medium AI's choices, and
    /// returns the position at the end of the turn (or after a few moves).
    /// (Also playing the next opponent's turn was tried: it made the AI weaker.)
    fn play_rest_of_turn(&mut self, game: Game) -> Game {
        let player = self.player_index;
        let mut planner = OfflineAi {
            player_index: player,
            level: Level::Medium,
            max_candidates: Some(MAX_CANDIDATES_LOOKAHEAD),
            weights: Weights::MEDIUM,
            rng: self.rng.clone(),
            actions: AiActions::new(),
            missions: self.missions.clone(),
        };
        self.rng.next_seed();
        play_turn(&mut planner, game)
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
        let max = self.max_candidates.unwrap_or(match self.level {
            Level::Easy => MAX_CANDIDATES_EASY,
            Level::Medium | Level::Hard => MAX_CANDIDATES_MEDIUM,
        });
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

/// How much each part of a position is worth to the AI.
#[derive(Clone, Debug)]
pub struct Weights {
    pub victory_point: f64,
    pub opponent_victory_point: f64,
    pub city: f64,
    pub city_size: f64,
    pub happy: f64,
    pub angry: f64,
    pub unit: f64,
    pub settler: f64,
    pub advance: f64,
    pub resource: f64,
    pub gold: f64,
    pub token: f64,
}

impl Weights {
    /// The medium AI's weights.
    pub const MEDIUM: Weights = Weights {
        victory_point: 10.0,
        opponent_victory_point: 3.0,
        city: 4.0,
        city_size: 1.5,
        happy: 1.0,
        angry: -2.0,
        unit: 1.0,
        settler: 1.5,
        advance: 1.0,
        resource: 0.4,
        gold: 0.5,
        token: 0.6,
    };

    /// Parses 12 comma separated numbers, in field order (used to tune the AI).
    #[must_use]
    pub fn parse(s: &str) -> Option<Weights> {
        let v = s
            .split(',')
            .map(|x| x.trim().parse::<f64>().ok())
            .collect::<Option<Vec<_>>>()?;
        (v.len() == 12).then(|| Weights {
            victory_point: v[0],
            opponent_victory_point: v[1],
            city: v[2],
            city_size: v[3],
            happy: v[4],
            angry: v[5],
            unit: v[6],
            settler: v[7],
            advance: v[8],
            resource: v[9],
            gold: v[10],
            token: v[11],
        })
    }
}

/// How good the position is for `player`, with the medium AI's weights.
#[must_use]
pub fn evaluate(game: &Game, player: usize) -> f64 {
    evaluate_with(game, player, &Weights::MEDIUM)
}

/// How good the position is for `player`: victory points first, then what produces them
/// (cities, their size and mood, units, advances and resources), minus the best opponent's
/// points.
#[must_use]
pub fn evaluate_with(game: &Game, player: usize, w: &Weights) -> f64 {
    let p = &game.players[player];
    let mut score = f64::from(p.victory_points(game)) * w.victory_point;
    for city in &p.cities {
        score += w.city + city.size() as f64 * w.city_size;
        score += match city.mood_state {
            MoodState::Happy => w.happy,
            MoodState::Neutral => 0.0,
            MoodState::Angry => w.angry,
        };
    }
    for unit in &p.units {
        score += if unit.is_settler() { w.settler } else { w.unit };
    }
    score += p.advances.len() as f64 * w.advance;
    let r = &p.resources;
    score += f64::from(r.food + r.wood + r.ore + r.ideas) * w.resource
        + f64::from(r.gold) * w.gold
        + f64::from(r.mood_tokens + r.culture_tokens) * w.token;
    let best_opponent = game
        .players
        .iter()
        .filter(|o| o.index != player && o.is_human())
        .map(|o| f64::from(o.victory_points(game)))
        .fold(0.0, f64::max);
    score - best_opponent * w.opponent_victory_point
}

/// Plays `ai`'s moves until its turn (or the round) ends, at most `HARD_TURN_DEPTH` moves.
fn play_turn(ai: &mut OfflineAi, mut game: Game) -> Game {
    let player = ai.player_index;
    let round = (game.age, game.round);
    for _ in 0..HARD_TURN_DEPTH {
        if matches!(game.state, GameState::Finished)
            || game.active_player() != player
            || (game.age, game.round) != round
        {
            break;
        }
        let Some(action) = ai.next_action(&game) else {
            break;
        };
        match play(&game, &action, player) {
            Some(next) => game = next,
            None => break,
        }
    }
    game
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
        /// `level` is "easy", "medium" or "hard". `seed` should be random; it only drives the AI's
        /// own choices.
        #[wasm_bindgen(constructor)]
        #[must_use]
        pub fn new(player: usize, level: &str, seed: f64) -> WasmOfflineAi {
            console_error_panic_hook::set_once();
            let level = match level {
                "easy" => Level::Easy,
                "medium" => Level::Medium,
                "hard" => Level::Hard,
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
