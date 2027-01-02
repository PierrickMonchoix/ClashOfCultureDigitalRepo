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
//! - [`Level::Expert`] is the Monte Carlo AI of [`crate::ai`], single threaded and time
//!   boxed: it simulates many games to the end with random moves for every legal move.
//! - [`Level::Master`] is the same search with more time, whose simulations stop after a
//!   hundred moves and score the position (points and what produces them) instead.
//! - [`Level::Neural`] is the same search again, with short simulations whose final
//!   position is judged by a neural network trained on AI games ([`crate::ai_net`]): the
//!   probability of winning the game, instead of the points of the moment. Its simulated
//!   moves follow simple rules ([`Rollout::Rules`]), and the network also sees the AI's
//!   own hand ([`crate::ai_features::encode_with_hand`]).
//! - [`Level::Planner`] plays no random games: for each legal move, it builds the best
//!   complete turns it can find (beam search, widened while time remains), and the network
//!   judges the position at the end of each turn.

use crate::action::{Action, ActionType};
use crate::advance::AdvanceAction;
use crate::ai_actions::AiActions;
use crate::ai_features::encode;
use crate::ai_missions::ActiveMissions;
use crate::ai_net::{PolicyNet, ValueNet};
use crate::city::MoodState;
use crate::construct::available_buildings;
use crate::game::{Game, GameContext, GameState};
use crate::movement::MovementAction;
use crate::payment::PaymentOptions;
use crate::player::CostTrigger;
use crate::playing_actions::{PlayingAction, PlayingActionType};
use crate::position::Position;
use crate::recruit::{Recruit, recruit_cost};
use crate::resource_pile::ResourcePile;
use crate::unit::{UnitType, Units};
use crate::utils::{self, Rng};

/// Upper bound of candidate moves checked per decision, to keep each move fast.
const MAX_CANDIDATES_EASY: usize = 40;
const MAX_CANDIDATES_MEDIUM: usize = 80;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Easy,
    Medium,
    Hard,
    Expert,
    Master,
    Neural,
    Planner,
}

/// Expert AI: thinking time per decision, in milliseconds (wall clock: a slower device plays
/// fewer simulated games in the same time).
pub const EXPERT_THINK_MS: f64 = 8000.0;
/// Expert AI: at most this many moves are simulated.
const EXPERT_MAX_MOVES: usize = 40;
/// Expert AI: evaluation rounds; after each, the worse half of the moves is dropped.
const EXPERT_PRUNING_ROUNDS: usize = 3;

/// Master AI: thinking time per decision, in milliseconds.
pub const MASTER_THINK_MS: f64 = 20000.0;
/// Master AI: moves played in each simulation before the position is scored.
const MASTER_HORIZON: usize = 100;

/// Neural AI: thinking time per decision, in milliseconds.
pub const NEURAL_THINK_MS: f64 = 5000.0;
/// Neural AI: moves played in each simulation before the network judges the position.
const NEURAL_HORIZON: usize = 20;

/// Planner AI: thinking time per decision, in milliseconds.
pub const PLANNER_THINK_MS: f64 = 2000.0;
/// Planner AI: at most this many moves are planned in one turn.
const PLANNER_TURN_DEPTH: usize = 16;
/// Planner AI: widest beam (turns kept per first move and step).
const PLANNER_MAX_WIDTH: usize = 16;

/// How the Monte Carlo AIs judge the position where a simulation stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judge {
    /// Points and what produces them ([`strength`]).
    Strength,
    /// Probability of winning, by the neural network (falls back to [`Judge::Strength`]
    /// if the network does not fit the rules content).
    Network,
}

/// Search settings of the Monte Carlo AIs (expert, master and neural).
#[derive(Clone, Debug)]
pub struct Search {
    /// Thinking time per decision, in milliseconds (wall clock).
    pub think_ms: f64,
    /// At most this many moves are simulated (the most promising ones).
    pub max_moves: usize,
    /// Evaluation rounds; after each, the worse half of the moves is dropped.
    pub rounds: usize,
    /// `None`: simulated games are played to the end and scored by victory points.
    /// `Some(n)`: they stop after `n` moves and the position is scored by [`strength`].
    pub horizon: Option<usize>,
    /// Same random choices for every move in a round (fairer comparison).
    pub common_seeds: bool,
    /// How a simulation's final position is judged (when `horizon` is set).
    pub judge: Judge,
    /// The move network chooses which moves are simulated (before `max_moves` applies).
    pub policy: bool,
    /// More payments and smaller recruitments than the original move list
    /// ([`wider_moves`]).
    pub wide: bool,
    /// How moves are chosen in the simulated games.
    pub rollout: Rollout,
}

/// Move choice in the simulated games of the Monte Carlo AIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rollout {
    /// The original AI's: a kind of move, then a move of that kind, uniformly at random.
    Random,
    /// Kinds of move weighted by simple rules (cities, wonders, advances and buildings
    /// first), then a move at random.
    Rules,
    /// Same kinds, then the best of a few moves of that kind by [`strength`].
    Greedy,
}

impl Search {
    pub const EXPERT: Search = Search {
        think_ms: EXPERT_THINK_MS,
        max_moves: EXPERT_MAX_MOVES,
        rounds: EXPERT_PRUNING_ROUNDS,
        horizon: None,
        common_seeds: false,
        judge: Judge::Strength,
        policy: false,
        wide: false,
        rollout: Rollout::Random,
    };
    /// Simulations stopped after 100 moves (about 4 rounds of a 2-player game) are cheaper
    /// and less noisy than complete games. With 2.5 times the expert's time (accelerated
    /// games: 1 s against 0.4 s), it won 14 of 16 games against the expert, 1 draw, +7 points
    /// on average (more time with complete games: 11 of 12, +5 points).
    pub const MASTER: Search = Search {
        think_ms: MASTER_THINK_MS,
        max_moves: EXPERT_MAX_MOVES,
        rounds: EXPERT_PRUNING_ROUNDS,
        horizon: Some(MASTER_HORIZON),
        common_seeds: false,
        judge: Judge::Strength,
        policy: false,
        wide: false,
        rollout: Rollout::Random,
    };
    /// Simulations of 20 moves judged by the network: a position judged by the network is
    /// worth many random games, so a quarter of the master's time is enough.
    /// Simulated moves follow simple rules ([`Rollout::Rules`]): 93 wins, 13 draws, 54 losses
    /// in 160 games against random ones; with the network that sees the AI's own hand as
    /// well, 98 wins, 7 draws, 55 losses.
    pub const NEURAL: Search = Search {
        think_ms: NEURAL_THINK_MS,
        max_moves: EXPERT_MAX_MOVES,
        rounds: EXPERT_PRUNING_ROUNDS,
        horizon: Some(NEURAL_HORIZON),
        common_seeds: false,
        judge: Judge::Network,
        policy: false,
        wide: false,
        rollout: Rollout::Rules,
    };
    /// The planner only uses the thinking time and the network (`max_moves`: at most this
    /// many first moves are planned, the network's favourites; `rounds`: widest beam;
    /// `horizon`: `Some` to also play the next player's turn before judging).
    pub const PLANNER: Search = Search {
        think_ms: PLANNER_THINK_MS,
        max_moves: EXPERT_MAX_MOVES,
        rounds: PLANNER_MAX_WIDTH,
        horizon: None,
        common_seeds: false,
        judge: Judge::Network,
        policy: false,
        wide: false,
        rollout: Rollout::Random,
    };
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
    /// Monte Carlo settings (expert, master and neural AIs).
    pub search: Search,
    /// Another network than the compiled-in one (to compare networks in tests).
    pub value_net: Option<&'static ValueNet>,
    /// Another move network than the compiled-in one (to compare networks in tests).
    pub policy_net: Option<&'static PolicyNet>,
    /// When set, Monte Carlo decisions are recorded here (training data for the move
    /// network): the position, what each legal move changes, and the move chosen.
    pub trace: Option<Vec<DecisionTrace>>,
    #[allow(clippy::type_complexity)]
    pending_trace: Option<(Vec<u8>, Vec<(Action, Vec<(u16, i16)>)>)>,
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
            search: match level {
                Level::Master => Search::MASTER,
                Level::Neural => Search::NEURAL,
                Level::Planner => Search::PLANNER,
                _ => Search::EXPERT,
            },
            rng,
            actions: AiActions::new(),
            missions: None,
            value_net: None,
            policy_net: None,
            trace: None,
            pending_trace: None,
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
            Level::Planner => self.plan(game, candidates),
            Level::Expert | Level::Master | Level::Neural => {
                let action = self.monte_carlo(game, candidates);
                if let (Some(trace), Some((before, moves)), Some(chosen)) =
                    (&mut self.trace, self.pending_trace.take(), &action)
                    && let Some(chosen) = moves.iter().position(|(a, _)| a == chosen)
                {
                    trace.push(DecisionTrace {
                        before,
                        deltas: moves.into_iter().map(|(_, d)| d).collect(),
                        chosen,
                    });
                }
                action
            }
        }
    }

    /// Expert AI: the Monte Carlo method of [`crate::ai`], single threaded and time boxed.
    /// Every legal move is judged by simulating games to the end with random moves; after
    /// each round the worse half is dropped, and the best average wins.
    #[allow(clippy::too_many_lines)]
    fn monte_carlo(&mut self, game: &Game, mut candidates: Vec<Action>) -> Option<Action> {
        let player = self.player_index;
        let start = now_ms();
        // The original AI's move list (with unit missions), checked by the engine.
        if let Some(missions) = &self.missions {
            let all = crate::ai::get_actions(&mut self.actions, game, missions);
            if !all.is_empty() {
                candidates = all.into_iter().map(|(_, a)| a).collect();
                if self.search.wide {
                    let extra = wider_moves(game, player, &candidates);
                    candidates.extend(extra);
                }
                candidates.extend(forced_actions(game));
            }
        }
        let mut unique: Vec<Action> = Vec::new();
        for action in candidates {
            if !unique.contains(&action) {
                unique.push(action);
            }
        }
        // Only the most promising moves (medium AI's opinion, or the network's) get
        // simulated, so that slow devices still give each of them a few games within the
        // time budget.
        let mut scored = self.scored_moves(game, unique);
        let net = if self.search.judge == Judge::Network {
            self.value_net.or_else(|| ValueNet::get(game))
        } else {
            None
        };
        if let Some(net) = net {
            for (score, action, after) in &mut scored {
                *score = net.win_probability(after, player) + self.movement_bonus(action) / 100.0;
            }
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        }
        self.pending_trace = None;
        if (self.trace.is_some() || self.search.policy) && scored.len() > 1 {
            let before = encode(game, player);
            let mut deltas: Vec<Vec<(u16, i16)>> = scored
                .iter()
                .map(|(_, _, after)| move_delta(&before, &encode(after, player)))
                .collect();
            let policy = if self.search.policy {
                self.policy_net.or_else(|| PolicyNet::get(game))
            } else {
                None
            };
            if let Some(policy) = policy {
                // The move network's favourites first.
                let logits = policy.logits(&before, &deltas);
                let mut order: Vec<usize> = (0..scored.len()).collect();
                order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
                let mut s: Vec<Option<(f64, Action, Game)>> =
                    scored.into_iter().map(Some).collect();
                let mut d: Vec<Option<Vec<(u16, i16)>>> = deltas.into_iter().map(Some).collect();
                scored = order.iter().map(|&i| s[i].take().expect("once")).collect();
                deltas = order.iter().map(|&i| d[i].take().expect("once")).collect();
            }
            if self.trace.is_some() {
                let actions = scored.iter().map(|(_, a, _)| a.clone());
                self.pending_trace = Some((before, actions.zip(deltas).collect()));
            }
        }
        let mut moves: Vec<(Action, Game)> = scored
            .into_iter()
            .take(self.search.max_moves)
            .map(|(_, action, after)| (action, after))
            .collect();
        if moves.len() <= 1 {
            return moves.pop().map(|(a, _)| a);
        }
        let missions = self
            .missions
            .clone()
            .unwrap_or_else(|| ActiveMissions::new(game, player, &mut self.rng, None));
        let players_missions = missions.get_players_active_missions(game, &mut self.rng);

        let search = self.search.clone();
        let mut scores = vec![0.0; moves.len()];
        for round in 0..search.rounds {
            let remaining = search.think_ms - (now_ms() - start);
            if remaining <= 0.0 && round > 0 {
                break;
            }
            let per_move = remaining.max(0.0) / moves.len() as f64 / (search.rounds - round) as f64;
            let round_seed = self.rng.seed;
            for (j, (_, after)) in moves.iter().enumerate() {
                if search.common_seeds {
                    self.rng.seed = round_seed;
                }
                let move_start = now_ms();
                let mut total = 0.0;
                let mut runs = 0;
                // At least one simulation per move and round, then as many as time allows.
                while runs == 0 || now_ms() - move_start < per_move {
                    self.rng.seed = self.rng.seed.wrapping_add(1);
                    self.rng.next_seed();
                    total += rollout_score(
                        self.rng.clone(),
                        player,
                        after,
                        players_missions.clone(),
                        search.horizon,
                        net,
                        search.rollout,
                    );
                    runs += 1;
                }
                scores[j] = utils::new_average(scores[j], total / f64::from(runs), round);
            }
            let median = utils::median(&scores);
            let kept: Vec<bool> = scores.iter().map(|s| *s >= median).collect();
            let mut k = kept.iter();
            moves.retain(|_| *k.next().expect("same length"));
            let mut k = kept.iter();
            scores.retain(|_| *k.next().expect("same length"));
            if moves.len() <= 1 {
                break;
            }
        }
        scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| moves.swap_remove(i).0)
    }

    /// Planner AI: for each legal move, the rest of the turn is planned by a beam search (at
    /// each step, the `width` best turns so far by the network are continued), and the
    /// network judges where each turn ends. The beam is widened (1, 2, 4...) while time
    /// remains; the move with the best end of turn is played. No random games: the same
    /// position always gets the same answer, and a first pass costs well under a second.
    fn plan(&mut self, game: &Game, candidates: Vec<Action>) -> Option<Action> {
        let player = self.player_index;
        let Some(net) = self.value_net.or_else(|| ValueNet::get(game)) else {
            return self.monte_carlo(game, candidates);
        };
        let start = now_ms();
        if game.state == GameState::ChooseCivilization {
            return candidates.into_iter().next();
        }
        let mut missions = self
            .missions
            .clone()
            .unwrap_or_else(|| ActiveMissions::new(game, player, &mut self.rng, None));
        let mut firsts: Vec<(f64, Action, Game)> = Vec::new();
        for action in self.plan_moves(game, &mut missions, candidates, player) {
            if let Some(after) = play(game, &action, player) {
                let p = net.win_probability(&after, player) + self.movement_bonus(&action) / 100.0;
                firsts.push((p, action, after));
            }
        }
        firsts.sort_by(|a, b| b.0.total_cmp(&a.0));
        firsts.truncate(self.search.max_moves);
        if firsts.len() <= 1 {
            return firsts.pop().map(|(_, a, _)| a);
        }
        let mut best = vec![f64::MIN; firsts.len()];
        let mut width = 1;
        'widen: while width <= self.search.rounds.max(1) {
            for (j, (_, _, after)) in firsts.iter().enumerate() {
                // Out of time: the moves not planned yet (the network's least favourites
                // after the first two) are left out.
                if (width > 1 || j >= 2) && now_ms() - start > self.search.think_ms {
                    break 'widen;
                }
                let (mut end, end_game) = self.plan_turn(net, after, &missions, width, player);
                if self.search.horizon.is_some() {
                    end = self.answer(net, &end_game);
                }
                best[j] = best[j].max(end);
            }
            width *= 2;
        }
        best.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| firsts.swap_remove(i).1)
    }

    /// The AI's probability of winning (by the network) after the next player's greedy
    /// turn: each of their moves is the one the network likes best for them.
    fn answer(&mut self, net: &ValueNet, game: &Game) -> f64 {
        let player = self.player_index;
        let next = game.active_player();
        if matches!(game.state, GameState::Finished) || next == player {
            return net.win_probability(game, player);
        }
        let missions = ActiveMissions::new(game, next, &mut self.rng, None);
        let (_, end) = self.plan_turn(net, game, &missions, 1, next);
        net.win_probability(&end, player)
    }

    /// The best end of turn found from `game` (the network's probability that the AI wins),
    /// keeping the `width` most promising turns at each step.
    fn plan_turn(
        &mut self,
        net: &ValueNet,
        game: &Game,
        missions: &ActiveMissions,
        width: usize,
        player: usize,
    ) -> (f64, Game) {
        let round = (game.age, game.round);
        let turn_over = |g: &Game| {
            matches!(g.state, GameState::Finished)
                || g.active_player() != player
                || (g.age, g.round) != round
        };
        let mut best: (f64, Option<Game>) = (f64::MIN, None);
        let mut beam: Vec<(f64, Game, ActiveMissions)> = vec![(
            net.win_probability(game, player),
            game.clone(),
            missions.clone(),
        )];
        for depth in 0..=PLANNER_TURN_DEPTH {
            let mut next: Vec<(f64, Game, ActiveMissions)> = Vec::new();
            for (score, game, mut missions) in beam {
                if turn_over(&game) || depth == PLANNER_TURN_DEPTH {
                    if score > best.0 {
                        best = (score, Some(game));
                    }
                    continue;
                }
                let moves = self.plan_moves(&game, &mut missions, Vec::new(), player);
                let before = next.len();
                for action in moves {
                    if let Some(after) = play(&game, &action, player) {
                        let p = net.win_probability(&after, player);
                        let bonus = if missions.missions.iter().any(|m| {
                            matches!(&action, Action::Movement(a) if m.next_action.as_ref() == Some(a))
                        }) {
                            0.008
                        } else {
                            0.0
                        };
                        next.push((p + bonus, after, missions.clone()));
                    }
                }
                if next.len() == before && score > best.0 {
                    best = (score, Some(game));
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_by(|a, b| b.0.total_cmp(&a.0));
            next.truncate(width);
            beam = next;
        }
        (best.0, best.1.unwrap_or_else(|| game.clone()))
    }

    /// Moves considered by the planner: the original AI's move list (with unit missions),
    /// or `fallback` if it has none, plus ending the turn; without duplicates.
    fn plan_moves(
        &mut self,
        game: &Game,
        missions: &mut ActiveMissions,
        fallback: Vec<Action>,
        player: usize,
    ) -> Vec<Action> {
        if crate::ai::can_move(game, player) {
            missions.update(game, &mut self.rng, None);
        }
        let all = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::ai::get_actions(&mut self.actions, game, missions)
        }))
        .unwrap_or_default();
        let mut moves: Vec<Action> = if all.is_empty() {
            fallback
        } else {
            all.into_iter().map(|(_, a)| a).collect()
        };
        moves.extend(forced_actions(game));
        let mut unique: Vec<Action> = Vec::new();
        for action in moves {
            if !unique.contains(&action) {
                unique.push(action);
            }
        }
        unique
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
            search: Search::EXPERT,
            rng: self.rng.clone(),
            actions: AiActions::new(),
            missions: self.missions.clone(),
            value_net: self.value_net,
            policy_net: self.policy_net,
            trace: None,
            pending_trace: None,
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
            Level::Medium
            | Level::Hard
            | Level::Expert
            | Level::Master
            | Level::Neural
            | Level::Planner => MAX_CANDIDATES_MEDIUM,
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

/// A simulated game that has not ended after this many moves is scored as it stands (the
/// random moves of [`crate::ai`]'s simulations can loop forever in rare positions).
const ROLLOUT_MAX_MOVES: usize = 3000;

/// Plays random moves (the Monte Carlo rollout policy of [`crate::ai`]) for every player,
/// until the game ends or for `horizon` moves. A finished game is scored like
/// [`crate::ai`] does: `player`'s points minus the best opponent's. Otherwise, by how much
/// stronger `player` is than the best opponent, see [`strength`].
fn rollout_score(
    mut rng: Rng,
    player: usize,
    after: &Game,
    mut missions: Vec<ActiveMissions>,
    horizon: Option<usize>,
    net: Option<&ValueNet>,
    rollout: Rollout,
) -> f64 {
    let mut game = Game::from_data(after.cloned_data(), after.cache.clone(), GameContext::AI);
    let mut ai = AiActions::new();
    for _ in 0..horizon.unwrap_or(ROLLOUT_MAX_MOVES) {
        if matches!(game.state, GameState::Finished) {
            break;
        }
        let current = game.active_player();
        if crate::ai::can_move(&game, current) {
            missions[current].update(&game, &mut rng, None);
        }
        let action = match rollout {
            Rollout::Random => {
                crate::ai::choose_monte_carlo_action(&mut ai, &game, &mut rng, &missions[current])
            }
            _ => rollout_action(&mut ai, &game, &mut rng, &missions[current], rollout),
        };
        game = crate::action::execute_action(game, action, current);
    }
    if horizon.is_none() {
        let points = |p: &crate::player::Player| f64::from(p.victory_points(&game));
        let best_opponent = game
            .players
            .iter()
            .filter(|o| o.index != player)
            .map(points)
            .fold(0.0, f64::max);
        return points(&game.players[player]) - best_opponent;
    }
    if let Some(net) = net {
        if !matches!(game.state, GameState::Finished) {
            return net.win_probability(&game, player);
        }
        let points = |p: &crate::player::Player| p.victory_points(&game);
        let best_opponent = game
            .players
            .iter()
            .filter(|o| o.index != player && o.is_human())
            .map(points)
            .fold(f32::MIN, f32::max);
        let me = points(&game.players[player]);
        return if me > best_opponent {
            1.0
        } else if me < best_opponent {
            0.0
        } else {
            0.5
        };
    }
    let best_opponent = game
        .players
        .iter()
        .filter(|o| o.index != player && o.is_human())
        .map(|o| strength(&game, o.index))
        .fold(f64::MIN, f64::max);
    strength(&game, player) - best_opponent
}

/// A move of a simulated game, by simple rules ([`Rollout::Rules`], [`Rollout::Greedy`]).
fn rollout_action(
    ai: &mut AiActions,
    game: &Game,
    rng: &mut Rng,
    missions: &ActiveMissions,
    rollout: Rollout,
) -> Action {
    let all = crate::ai::get_actions(ai, game, missions);
    if all.is_empty() {
        return crate::ai::forced_action(game);
    }
    let mut groups: Vec<(ActionType, Vec<Action>)> = Vec::new();
    for (t, a) in all {
        match groups.iter_mut().find(|(g, _)| *g == t) {
            Some((_, v)) => v.push(a),
            None => groups.push((t, vec![a])),
        }
    }
    let weights: Vec<f64> = groups
        .iter()
        .map(|(t, _)| match t {
            ActionType::Playing(p) => match p {
                PlayingActionType::FoundCity | PlayingActionType::WonderCard(_) => 4.0,
                PlayingActionType::Advance | PlayingActionType::Construct => 3.0,
                PlayingActionType::Collect
                | PlayingActionType::Recruit
                | PlayingActionType::ActionCard(_) => 2.0,
                _ => 1.0,
            },
            ActionType::Movement => 2.0,
            _ => 1.0,
        })
        .collect();
    let g = utils::weighted_random_selection(&weights, rng);
    let mut actions = groups.swap_remove(g).1;
    if rollout == Rollout::Greedy && actions.len() > 1 {
        let player = game.active_player();
        let mut best: Option<(f64, Action)> = None;
        for _ in 0..GREEDY_ROLLOUT_SAMPLES.min(actions.len()) {
            let action = actions.swap_remove(rng.range(0, actions.len()));
            let score =
                play(game, &action, player).map_or(f64::MIN, |after| strength(&after, player));
            if best.as_ref().is_none_or(|(s, _)| score > *s) {
                best = Some((score, action));
            }
        }
        return best.expect("at least one").1;
    }
    let i = rng.range(0, actions.len());
    actions.swap_remove(i)
}

/// [`Rollout::Greedy`]: moves compared in each step of a simulated game.
const GREEDY_ROLLOUT_SAMPLES: usize = 3;

/// How strong `player` is, in victory points: points scored, plus what produces them
/// (the medium AI's weights, divided by the weight of a point).
#[must_use]
pub fn strength(game: &Game, player: usize) -> f64 {
    let w = Weights {
        opponent_victory_point: 0.0,
        ..Weights::MEDIUM
    };
    evaluate_with(game, player, &w) / w.victory_point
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

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = Date, js_name = now)]
    fn date_now() -> f64;
}

/// Milliseconds from an arbitrary start (`std::time` is not available in the browser).
fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        date_now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
            * 1000.0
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

/// One decision of a Monte Carlo AI, recorded to train the move network.
#[derive(Clone, Debug)]
pub struct DecisionTrace {
    /// The position before the move ([`encode`]).
    pub before: Vec<u8>,
    /// For each legal move: the values it changes (index, new value - old value).
    pub deltas: Vec<Vec<(u16, i16)>>,
    /// Index of the move played.
    pub chosen: usize,
}

/// What a move changes in the encoded position: (index, after - before) where different.
fn move_delta(before: &[u8], after: &[u8]) -> Vec<(u16, i16)> {
    before
        .iter()
        .zip(after)
        .enumerate()
        .filter(|(_, (b, a))| b != a)
        .map(|(i, (b, a))| (i as u16, i16::from(*a) - i16::from(*b)))
        .collect()
}

/// Moves the original move list leaves out: other ways to pay for its advances and
/// buildings (less of each resource, or more gold), and smaller recruitments (one or two
/// units of a type, or two different units) in the cities where it recruits. The engine
/// checks them when they are played.
fn wider_moves(game: &Game, player: usize, actions: &[Action]) -> Vec<Action> {
    let p = game.player(player);
    let mut extra = Vec::new();
    let mut cities: Vec<Position> = Vec::new();
    for action in actions {
        match action {
            Action::Playing(PlayingAction::Advance(a)) => {
                let cost = p
                    .advance_cost(a.advance, game, CostTrigger::NoModifiers)
                    .cost;
                for payment in other_payments(&cost, &p.resources, &a.payment) {
                    extra.push(Action::Playing(PlayingAction::Advance(AdvanceAction::new(
                        a.advance, payment,
                    ))));
                }
            }
            Action::Playing(PlayingAction::Construct(c)) => {
                let cost = available_buildings(game, player, c.city_position, &[])
                    .into_iter()
                    .find(|(b, _)| *b == c.city_piece);
                if let Some((_, cost)) = cost {
                    for payment in other_payments(&cost.cost, &p.resources, &c.payment) {
                        let mut c = c.clone();
                        c.payment = payment;
                        extra.push(Action::Playing(PlayingAction::Construct(c)));
                    }
                }
            }
            Action::Playing(PlayingAction::Recruit(r)) if !cities.contains(&r.city_position) => {
                cities.push(r.city_position);
            }
            _ => {}
        }
    }
    let types = [
        UnitType::Settler,
        UnitType::Infantry,
        UnitType::Ship,
        UnitType::Cavalry,
        UnitType::Elephant,
    ];
    for city in cities {
        for (i, first) in types.iter().enumerate() {
            for second in std::iter::once(None).chain(types[i..].iter().map(Some)) {
                let mut units = Units::empty();
                units += first;
                if let Some(second) = second {
                    units += second;
                }
                let Ok(cost) = recruit_cost(game, p, &units, city, &[], CostTrigger::NoModifiers)
                else {
                    continue;
                };
                if let Some(payment) = cost.cost.first_valid_payment(&p.resources) {
                    extra.push(Action::Playing(PlayingAction::Recruit(Recruit::new(
                        &units, city, payment,
                    ))));
                }
            }
        }
    }
    extra
}

/// Other valid payments of the same amount in food, wood, ore, ideas and gold: for each
/// of the first four, the one using the least of it (then the least gold), and the one
/// using the most gold.
fn other_payments(
    options: &PaymentOptions,
    available: &ResourcePile,
    chosen: &ResourcePile,
) -> Vec<ResourcePile> {
    let n = chosen.amount();
    if n == 0
        || n > 12
        || chosen.amount() != chosen.food + chosen.wood + chosen.ore + chosen.ideas + chosen.gold
    {
        return Vec::new();
    }
    let mut valid: Vec<[u8; 5]> = Vec::new();
    for food in 0..=available.food.min(n) {
        for wood in 0..=available.wood.min(n - food) {
            for ore in 0..=available.ore.min(n - food - wood) {
                for ideas in 0..=available.ideas.min(n - food - wood - ore) {
                    let gold = n - food - wood - ore - ideas;
                    if gold > available.gold {
                        continue;
                    }
                    let pile = ResourcePile::new(food, wood, ore, ideas, gold, 0, 0);
                    if options.is_valid_payment(&pile) {
                        valid.push([food, wood, ore, ideas, gold]);
                    }
                }
            }
        }
    }
    let mut picked: Vec<[u8; 5]> = Vec::new();
    let mut pick = |best: Option<&[u8; 5]>| {
        if let Some(best) = best
            && !picked.contains(best)
        {
            picked.push(*best);
        }
    };
    for r in 0..4 {
        pick(valid.iter().min_by_key(|v| (v[r], v[4])));
    }
    pick(valid.iter().max_by_key(|v| v[4]));
    let chosen = [
        chosen.food,
        chosen.wood,
        chosen.ore,
        chosen.ideas,
        chosen.gold,
    ];
    picked
        .into_iter()
        .filter(|v| *v != chosen)
        .map(|v| ResourcePile::new(v[0], v[1], v[2], v[3], v[4], 0, 0))
        .collect()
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
        /// `level` is "easy", "medium", "hard", "expert", "master" or "neural". `seed` should be random; it only drives the AI's
        /// own choices.
        #[wasm_bindgen(constructor)]
        #[must_use]
        pub fn new(player: usize, level: &str, seed: f64) -> WasmOfflineAi {
            console_error_panic_hook::set_once();
            let level = match level {
                "easy" => Level::Easy,
                "medium" => Level::Medium,
                "hard" => Level::Hard,
                "expert" => Level::Expert,
                "master" => Level::Master,
                "neural" => Level::Neural,
                "planner" => Level::Planner,
                // Not player-facing: only the app's own code chooses the level.
                _ => panic!("Unknown AI level: {level}"),
            };
            WasmOfflineAi(OfflineAi::new(player, level, seed as u128))
        }

        /// Thinking time of the "expert" and "master" levels per decision, in milliseconds
        /// (for tests).
        #[wasm_bindgen(js_name = "setThinkMs")]
        pub fn set_think_ms(&mut self, ms: f64) {
            self.0.search.think_ms = ms;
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
