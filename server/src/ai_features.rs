//! Position encoding for a neural network that judges positions (offline AI).
//!
//! [`encode`] turns a game into a fixed length vector of small integers, from the point of
//! view of one player ("me"), against the best opponent (most victory points). It only reads
//! public information, plus the AI's own hand: the opponent's cards are only counted.
//!
//! The board is a grid of [`GRID_Q`] x [`GRID_R`] positions, which holds the whole map of a
//! 2-player game (the case the network is trained on). Tiles outside it are only counted.
//!
//! Every value is an integer in 0..=255 (counts; victory points are doubled since they come
//! in halves), so that datasets can be stored as one byte per value. The network scales them.
//! [`feature_names`] names every value: a trained network stores these names, so that a
//! change of the rules content (a new advance, a new wonder...) is detected instead of
//! silently feeding a network values in the wrong order.

use crate::advance::Advance;
use crate::city::MoodState;
use crate::city_pieces::{BUILDINGS, Building};
use crate::game::{Game, GameState};
use crate::map::Terrain;
use crate::player::Player;
use crate::special_advance::SpecialAdvance;
use crate::unit::UnitType;
use crate::victory_points::victory_points_parts;
use crate::wonder::Wonder;
use enumset::EnumSet;

/// Grid columns: q from [`GRID_Q_MIN`].
pub const GRID_Q: i32 = 7;
pub const GRID_Q_MIN: i32 = 0;
/// Grid rows: r from [`GRID_R_MIN`].
pub const GRID_R: i32 = 8;
pub const GRID_R_MIN: i32 = -1;

const TERRAINS: [&str; 7] = [
    "barren",
    "mountain",
    "fertile",
    "forest",
    "water",
    "unexplored",
    "exhausted",
];
const SIDES: [&str; 3] = ["me", "opp", "barbarians"];
const UNIT_SIDES: [&str; 4] = ["me", "opp", "barbarians", "pirates"];
const UNIT_TYPES: [&str; 6] = [
    "settler", "infantry", "cavalry", "elephant", "ship", "leader",
];

/// Who a piece belongs to, seen from "me".
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Me = 0,
    Opponent = 1,
    Barbarians = 2,
    Pirates = 3,
}

/// Collects the values (and, once, their names).
struct Encoder {
    values: Vec<u8>,
    names: Option<Vec<String>>,
}

impl Encoder {
    fn push(&mut self, name: impl FnOnce() -> String, value: f64) {
        if let Some(names) = &mut self.names {
            names.push(name());
        }
        // Saturating: counts never reach 255 in practice. Rounded without `f64::round`: in
        // the WebAssembly build, that symbol clashes with the engine's exported `round`.
        self.values.push((value.clamp(0.0, 255.0) + 0.5) as u8);
    }

    fn flag(&mut self, name: impl FnOnce() -> String, value: bool) {
        self.push(name, if value { 1.0 } else { 0.0 });
    }
}

/// The best opponent of `player`: the human player with the most victory points (ties: the
/// first one in turn order after `player`).
#[must_use]
pub fn best_opponent(game: &Game, player: usize) -> Option<usize> {
    let n = game.players.len();
    (1..n)
        .map(|i| (player + i) % n)
        .filter(|&i| game.players[i].is_human())
        .fold(None, |best: Option<(usize, f32)>, i| {
            let vp = game.players[i].victory_points(game);
            match best {
                Some((_, b)) if b >= vp => best,
                _ => Some((i, vp)),
            }
        })
        .map(|(i, _)| i)
}

/// The position seen by `player`, as [`feature_count`] values (see the module documentation).
#[must_use]
pub fn encode(game: &Game, player: usize) -> Vec<u8> {
    let mut e = Encoder {
        values: Vec::with_capacity(3200),
        names: None,
    };
    write(&mut e, game, player);
    e.values
}

/// [`encode`], followed by the contents of `player`'s own hand ([`write_hand`]): the
/// encoding of networks trained with the hand.
#[must_use]
pub fn encode_with_hand(game: &Game, player: usize) -> Vec<u8> {
    let mut e = Encoder {
        values: Vec::with_capacity(3400),
        names: None,
    };
    write(&mut e, game, player);
    write_hand(&mut e, game, player);
    e.values
}

/// The name of every value of [`encode_with_hand`].
///
/// # Panics
///
/// Panics if the game has no human player.
#[must_use]
pub fn feature_names_with_hand(game: &Game) -> Vec<String> {
    let mut e = Encoder {
        values: Vec::new(),
        names: Some(Vec::new()),
    };
    let player = game
        .players
        .iter()
        .position(Player::is_human)
        .expect("a human player");
    write(&mut e, game, player);
    write_hand(&mut e, game, player);
    e.names.expect("names")
}

/// `player`'s own hand (the opponent's stays hidden: only counted by [`encode`]).
/// - Each objective of the rules content: 0 if not in hand, otherwise 1 + how far it is
///   done, in tenths (11: it can be completed now).
/// - Each action card (by name, several cards share one): how many are in hand.
/// - Each wonder: whether its card is in hand.
fn write_hand(e: &mut Encoder, game: &Game, player: usize) {
    let p = &game.players[player];
    let held: Vec<&crate::objective_card::ObjectiveCard> = p
        .objective_cards
        .iter()
        .map(|id| game.cache.get_objective_card(*id))
        .collect();
    let mut seen: Vec<&str> = Vec::new();
    for o in game.cache.get_objectives() {
        if seen.contains(&o.name.as_str()) {
            continue;
        }
        seen.push(&o.name);
        let value = if held
            .iter()
            .any(|c| c.objectives.iter().any(|x| x.name == o.name))
        {
            1.0 + 10.0 * objective_done(game, p, o)
        } else {
            0.0
        };
        e.push(|| format!("my objective {}", o.name), value);
    }
    let mut names: Vec<&str> = Vec::new();
    for card in game.cache.get_action_cards() {
        if !names.contains(&card.civil_card.name.as_str()) {
            names.push(&card.civil_card.name);
        }
    }
    for name in names {
        let n = p
            .action_cards
            .iter()
            .filter(|id| game.cache.get_action_card(**id).civil_card.name == name)
            .count();
        e.push(|| format!("my action card {name}"), n as f64);
    }
    for w in EnumSet::<Wonder>::all() {
        e.push(
            || format!("my wonder card {w:?}"),
            f64::from(u8::from(p.wonder_cards.contains(&w))),
        );
    }
}

/// How far `player` is from completing an objective, 0 to 1 (1: it can be completed).
fn objective_done(game: &Game, p: &Player, o: &crate::objective_card::Objective) -> f64 {
    let check = o.instant_check.as_ref().or(o.status_phase_check.as_ref());
    if check.is_some_and(|c| c(game, p)) {
        return 1.0;
    }
    let Some(progress) = &o.progress else {
        return 0.0;
    };
    let parts = progress(game, p);
    if parts.is_empty() {
        return 0.0;
    }
    let sum: f64 = parts
        .iter()
        .map(|x| (x.current as f64 / x.target.max(1) as f64).min(1.0))
        .sum();
    // Not completable: at most 0.9.
    (sum / parts.len() as f64).min(0.9)
}

/// The name of every value of [`encode`] for this game's rules content.
///
/// # Panics
///
/// Panics if the game has no human player.
#[must_use]
pub fn feature_names(game: &Game) -> Vec<String> {
    let mut e = Encoder {
        values: Vec::new(),
        names: Some(Vec::new()),
    };
    let player = game
        .players
        .iter()
        .position(Player::is_human)
        .expect("a human player");
    write(&mut e, game, player);
    e.names.expect("names")
}

fn side(game: &Game, me: usize, owner: usize) -> Side {
    let civ = &game.players[owner].civilization;
    if owner == me {
        Side::Me
    } else if civ.is_barbarian() {
        Side::Barbarians
    } else if civ.is_pirates() {
        Side::Pirates
    } else {
        // Opponents other than the best one (3+ players) are shown with it on the board.
        Side::Opponent
    }
}

fn cell_index(q: i32, r: i32) -> Option<usize> {
    let (q, r) = (q - GRID_Q_MIN, r - GRID_R_MIN);
    ((0..GRID_Q).contains(&q) && (0..GRID_R).contains(&r)).then(|| (r * GRID_Q + q) as usize)
}

fn unit_type_index(unit_type: &UnitType) -> usize {
    match unit_type {
        UnitType::Settler => 0,
        UnitType::Infantry => 1,
        UnitType::Cavalry => 2,
        UnitType::Elephant => 3,
        UnitType::Ship => 4,
        UnitType::Leader(_) => 5,
    }
}

fn building_name(b: Building) -> String {
    format!("{b:?}").to_lowercase()
}

/// Per cell: terrain (7), city (16: owner side x3, size, happy, angry, 7 buildings,
/// buildings owned by me, by the opponent, wonders), units (4 sides x 6 types).
const CELL_VALUES: usize = 7 + 16 + 24;

#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn write(e: &mut Encoder, game: &Game, me: usize) {
    let cells = (GRID_Q * GRID_R) as usize;
    let mut board = vec![0.0f64; cells * CELL_VALUES];
    let mut outside = 0.0;
    let opp = best_opponent(game, me);

    for (pos, terrain) in &game.map.tiles {
        let Some(c) = cell_index(pos.q, pos.r) else {
            outside += 1.0;
            continue;
        };
        let t = match terrain {
            Terrain::Barren => 0,
            Terrain::Mountain => 1,
            Terrain::Fertile => 2,
            Terrain::Forest => 3,
            Terrain::Water => 4,
            Terrain::Unexplored => 5,
            Terrain::Exhausted(_) => 6,
        };
        board[c * CELL_VALUES + t] = 1.0;
    }
    for p in &game.players {
        let s = side(game, me, p.index);
        for city in &p.cities {
            let Some(c) = cell_index(city.position.q, city.position.r) else {
                continue;
            };
            let base = c * CELL_VALUES + 7;
            if s != Side::Pirates {
                board[base + s as usize] = 1.0;
            }
            board[base + 3] = city.size() as f64;
            board[base + 4] = f64::from(u8::from(city.mood_state == MoodState::Happy));
            board[base + 5] = f64::from(u8::from(city.mood_state == MoodState::Angry));
            for (i, (_, owner)) in city.pieces.building_owners().iter().enumerate() {
                if let Some(owner) = owner {
                    board[base + 6 + i] = 1.0;
                    match side(game, me, *owner) {
                        Side::Me => board[base + 13] += 1.0,
                        Side::Opponent => board[base + 14] += 1.0,
                        _ => {}
                    }
                }
            }
            board[base + 15] = city.pieces.wonders.len() as f64;
        }
        for unit in &p.units {
            let Some(c) = cell_index(unit.position.q, unit.position.r) else {
                continue;
            };
            let s = if unit.pirate { Side::Pirates } else { s };
            board[c * CELL_VALUES + 23 + s as usize * 6 + unit_type_index(&unit.unit_type)] += 1.0;
        }
    }

    // Board values, cell by cell.
    for c in 0..cells {
        let (q, r) = (
            c as i32 % GRID_Q + GRID_Q_MIN,
            c as i32 / GRID_Q + GRID_R_MIN,
        );
        let v = &board[c * CELL_VALUES..(c + 1) * CELL_VALUES];
        let mut k = 0;
        let mut next = |e: &mut Encoder, name: &dyn Fn() -> String| {
            e.push(|| format!("cell {q},{r} {}", name()), v[k]);
            k += 1;
        };
        for t in TERRAINS {
            next(e, &|| format!("terrain {t}"));
        }
        for s in SIDES {
            next(e, &|| format!("city {s}"));
        }
        next(e, &|| "city size".to_string());
        next(e, &|| "city happy".to_string());
        next(e, &|| "city angry".to_string());
        for b in BUILDINGS {
            next(e, &|| format!("building {}", building_name(b)));
        }
        next(e, &|| "buildings owned by me".to_string());
        next(e, &|| "buildings owned by opp".to_string());
        next(e, &|| "wonders".to_string());
        for s in UNIT_SIDES {
            for u in UNIT_TYPES {
                next(e, &|| format!("units {s} {u}"));
            }
        }
    }
    e.push(|| "tiles outside grid".to_string(), outside);

    // Me, then the best opponent (all zero if there is none).
    for (label, p) in [("me", Some(me)), ("opp", opp)] {
        write_player(e, game, label, p.map(|i| &game.players[i]));
    }

    // Global values.
    let humans = game.players.iter().filter(|p| p.is_human()).count();
    e.push(|| "age".to_string(), f64::from(game.age));
    e.push(|| "round".to_string(), f64::from(game.round));
    e.push(|| "actions left".to_string(), f64::from(game.actions_left));
    e.flag(
        || "state movement".to_string(),
        matches!(game.state, GameState::Movement(_)),
    );
    e.flag(|| "event in progress".to_string(), !game.events.is_empty());
    let active = game.active_player();
    e.flag(|| "me active".to_string(), active == me);
    e.flag(|| "opp active".to_string(), Some(active) == opp);
    e.flag(
        || "me starting player".to_string(),
        game.starting_player_index == me,
    );
    e.push(|| "my seat".to_string(), me as f64);
    e.push(|| "human players".to_string(), humans as f64);
    e.push(
        || "wonders left".to_string(),
        game.wonders_left.len() as f64,
    );
    e.push(
        || "action cards left".to_string(),
        game.action_cards_left.len() as f64,
    );
    e.push(
        || "objective cards left".to_string(),
        game.objective_cards_left.len() as f64,
    );
    e.flag(
        || "without civilizations".to_string(),
        game.options.without_civilizations,
    );
}

#[allow(clippy::many_single_char_names)]
fn write_player(e: &mut Encoder, game: &Game, label: &str, p: Option<&Player>) {
    let push = |e: &mut Encoder, name: &dyn Fn() -> String, value: f64| {
        e.push(|| format!("{label} {}", name()), value);
    };
    let r = p.map(|p| p.resources.clone()).unwrap_or_default();
    let l = p.map(|p| p.resource_limit.clone()).unwrap_or_default();
    for (name, v) in [
        ("food", r.food),
        ("wood", r.wood),
        ("ore", r.ore),
        ("ideas", r.ideas),
        ("gold", r.gold),
        ("mood tokens", r.mood_tokens),
        ("culture tokens", r.culture_tokens),
        ("food limit", l.food),
        ("wood limit", l.wood),
        ("ore limit", l.ore),
        ("ideas limit", l.ideas),
        ("gold limit", l.gold),
    ] {
        push(e, &|| name.to_string(), f64::from(v));
    }

    // Victory points (doubled: they come in halves).
    let parts = p.map(|p| victory_points_parts(p, game));
    // Fixed names (the parts' own labels are display text).
    let names = [
        "city pieces",
        "advances",
        "objectives",
        "wonders",
        "events",
        "captured leaders",
    ];
    for (i, name) in names.iter().enumerate() {
        let v = parts.map_or(0.0, |parts| parts[i].1);
        push(e, &|| format!("vp x2 {name}"), f64::from(v) * 2.0);
    }
    let total = parts.map_or(0.0, |parts| parts.iter().map(|(_, v)| v).sum::<f32>());
    push(e, &|| "vp x2 total".to_string(), f64::from(total) * 2.0);

    // Pieces.
    let mut units = [0.0; 6];
    let mut cities = [0.0; 4];
    let (mut happy, mut angry) = (0.0, 0.0);
    if let Some(p) = p {
        for u in &p.units {
            units[unit_type_index(&u.unit_type)] += 1.0;
        }
        for c in &p.cities {
            cities[(c.size().clamp(1, 4)) - 1] += 1.0;
            match c.mood_state {
                MoodState::Happy => happy += 1.0,
                MoodState::Angry => angry += 1.0,
                MoodState::Neutral => {}
            }
        }
    }
    for (u, v) in UNIT_TYPES.iter().zip(units) {
        push(e, &|| format!("units {u}"), v);
    }
    for (i, v) in cities.iter().enumerate() {
        push(e, &|| format!("cities of size {}", i + 1), *v);
    }
    push(e, &|| "happy cities".to_string(), happy);
    push(e, &|| "angry cities".to_string(), angry);

    // Advances, special advances, wonders: one value each.
    let advances = p.map(|p| p.advances).unwrap_or_default();
    for a in EnumSet::<Advance>::all() {
        push(
            e,
            &|| format!("advance {a:?}"),
            f64::from(u8::from(advances.contains(a))),
        );
    }
    let specials = p.map(|p| p.special_advances).unwrap_or_default();
    for a in EnumSet::<SpecialAdvance>::all() {
        push(
            e,
            &|| format!("special advance {a:?}"),
            f64::from(u8::from(specials.contains(a))),
        );
    }
    for w in EnumSet::<Wonder>::all() {
        let built = p.is_some_and(|p| p.wonders_built.contains(&w));
        push(
            e,
            &|| format!("wonder built {w:?}"),
            f64::from(u8::from(built)),
        );
    }

    // Civilization (one value per civilization of the rules content).
    for civ in game
        .cache
        .get_civilizations()
        .iter()
        .filter(|c| c.is_human())
    {
        let is = p.is_some_and(|p| p.civilization.name == civ.name);
        push(
            e,
            &|| format!("civilization {}", civ.name),
            f64::from(u8::from(is)),
        );
    }

    // Hands are only counted (the opponent's cards are hidden).
    let count = |f: &dyn Fn(&Player) -> usize| p.map_or(0.0, |p| f(p) as f64);
    for (name, v) in [
        ("wonder cards", count(&|p| p.wonder_cards.len())),
        ("action cards", count(&|p| p.action_cards.len())),
        ("objective cards", count(&|p| p.objective_cards.len())),
        (
            "completed objectives",
            count(&|p| p.completed_objectives.len()),
        ),
        ("available leaders", count(&|p| p.available_leaders.len())),
        ("recruited leaders", count(&|p| p.recruited_leaders.len())),
        ("captured leaders", count(&|p| p.captured_leaders.len())),
        (
            "incident tokens",
            count(&|p| usize::from(p.incident_tokens)),
        ),
        ("captives", count(&|p| p.captives.len())),
    ] {
        push(e, &|| name.to_string(), v);
    }
}

/// Number of values of [`encode`] for this game's rules content.
#[must_use]
pub fn feature_count(game: &Game) -> usize {
    encode(
        game,
        game.players.iter().position(Player::is_human).unwrap_or(0),
    )
    .len()
}
