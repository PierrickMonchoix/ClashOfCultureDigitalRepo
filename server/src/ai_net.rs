//! Position judging network of the offline AI (see `IA-DEEP-LEARNING.md`).
//!
//! A small multilayer perceptron, trained by `training/train.py` on AI games, that reads a
//! position encoded by [`crate::ai_features`] and returns the probability that the player
//! wins the game. The weights are compiled in (`assets/ai-value.bin`, under 1 MB), so it
//! works offline, in the browser and on Android, without any library.
//!
//! The model stores a fingerprint of the feature names it was trained with: if the rules
//! content changes the encoding (a new advance, wonder...), the network is not used
//! ([`ValueNet::get`] returns `None`) and the AI falls back to its formula. A test fails
//! in that case, as a reminder to train the network again.

use crate::ai_features::{encode, encode_with_hand, feature_names, feature_names_with_hand};
use crate::game::Game;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

static MODEL: &[u8] = include_bytes!("../assets/ai-value.bin");

struct Layer {
    inputs: usize,
    outputs: usize,
    /// Input major (`inputs` x `outputs`): the first layer only visits non-zero inputs.
    weights: Vec<f32>,
    biases: Vec<f32>,
}

pub struct ValueNet {
    /// 1 / scale of each input.
    inv_scale: Vec<f32>,
    layers: Vec<Layer>,
    hash: [u8; 32],
    /// Trained with the AI's own hand ([`encode_with_hand`]); set by [`ValueNet::fits`].
    with_hand: std::sync::atomic::AtomicBool,
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let frac = f32::from(h & 0x3ff);
    match exp {
        0 => sign * frac * (2.0f32).powi(-24),
        31 => {
            if frac == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * (2.0f32).powi(exp - 15),
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let s = self.bytes.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
    }
    fn f32s(&mut self, n: usize) -> Option<Vec<f32>> {
        Some(
            self.take(n * 4)?
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }
    fn f16s(&mut self, n: usize) -> Option<Vec<f32>> {
        Some(
            self.take(n * 2)?
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
        )
    }
}

impl ValueNet {
    /// Reads a model in the format written by `training/train.py`.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<ValueNet> {
        let mut r = Reader { bytes, pos: 0 };
        // "COCV1" and 3 zero bytes (characters: not a string for the localization inventory).
        if r.take(8)? != [b'C', b'O', b'C', b'V', b'1', 0, 0, 0] {
            return None;
        }
        let sizes = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
        let hash: [u8; 32] = r.take(32)?.try_into().ok()?;
        let inv_scale = r.f32s(sizes[0])?.iter().map(|s| 1.0 / s).collect();
        let mut layers = Vec::new();
        for w in sizes.windows(2) {
            let (inputs, outputs) = (w[0], w[1]);
            // Stored output major: transpose to input major.
            let stored = r.f16s(inputs * outputs)?;
            let mut weights = vec![0.0; inputs * outputs];
            for o in 0..outputs {
                for i in 0..inputs {
                    weights[i * outputs + o] = stored[o * inputs + i];
                }
            }
            let biases = r.f32s(outputs)?;
            layers.push(Layer {
                inputs,
                outputs,
                weights,
                biases,
            });
        }
        (r.pos == bytes.len()).then_some(ValueNet {
            inv_scale,
            layers,
            hash,
            with_hand: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// The compiled-in network, if it was trained for this game's position encoding.
    #[must_use]
    pub fn get(game: &Game) -> Option<&'static ValueNet> {
        static NET: OnceLock<Option<ValueNet>> = OnceLock::new();
        NET.get_or_init(|| {
            let net = ValueNet::parse(MODEL)?;
            net.fits(game).then_some(net)
        })
        .as_ref()
    }

    /// A network read from a file, if it was trained for this game's position encoding
    /// (kept for the whole program: to compare networks in tests).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn load(path: &std::path::Path, game: &Game) -> Option<&'static ValueNet> {
        let net = ValueNet::parse(&std::fs::read(path).ok()?)?;
        net.fits(game).then(|| &*Box::leak(Box::new(net)))
    }

    /// Whether the network was trained with this game's position encoding.
    #[must_use]
    pub fn fits(&self, game: &Game) -> bool {
        for (names, with_hand) in [
            (feature_names(game), false),
            (feature_names_with_hand(game), true),
        ] {
            let names = names.join("\n") + "\n";
            if Sha256::digest(names.as_bytes()).as_slice() == self.hash
                && names.lines().count() == self.inv_scale.len()
            {
                self.with_hand
                    .store(with_hand, std::sync::atomic::Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// Probability that `player` wins, from the position alone.
    #[must_use]
    pub fn win_probability(&self, game: &Game, player: usize) -> f64 {
        let x = if self.with_hand.load(std::sync::atomic::Ordering::Relaxed) {
            encode_with_hand(game, player)
        } else {
            encode(game, player)
        };
        let first = &self.layers[0];
        let mut h = first.biases.clone();
        for (i, &v) in x.iter().enumerate() {
            if v != 0 {
                let v = f32::from(v) * self.inv_scale[i];
                let row = &first.weights[i * first.outputs..(i + 1) * first.outputs];
                for (hj, wj) in h.iter_mut().zip(row) {
                    *hj += v * wj;
                }
            }
        }
        for layer in &self.layers[1..] {
            for v in &mut h {
                *v = v.max(0.0);
            }
            let mut next = layer.biases.clone();
            for (i, &v) in h.iter().enumerate().take(layer.inputs) {
                if v != 0.0 {
                    let row = &layer.weights[i * layer.outputs..(i + 1) * layer.outputs];
                    for (nj, wj) in next.iter_mut().zip(row) {
                        *nj += v * wj;
                    }
                }
            }
            h = next;
        }
        1.0 / (1.0 + (-f64::from(h[0])).exp())
    }
}

static POLICY_MODEL: &[u8] = include_bytes!("../assets/ai-policy.bin");

/// Move network: which legal moves are worth simulating. A move is described by what it
/// changes in the encoded position ([`crate::ai_features`]), so every kind of move (unit
/// moves, buildings, advances, cards...) is read the same way.
///
/// logit(move) = v · relu(A · delta + B · position + c), trained by
/// `training/train_policy.py` to give the highest logit to the move the search chose.
pub struct PolicyNet {
    hidden: usize,
    inv_scale: Vec<f32>,
    inv_delta_scale: Vec<f32>,
    /// Input major (`inputs` x `hidden`).
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    v: Vec<f32>,
    hash: [u8; 32],
}

impl PolicyNet {
    /// Reads a model in the format written by `training/train_policy.py`.
    #[must_use]
    #[allow(clippy::many_single_char_names)]
    pub fn parse(bytes: &[u8]) -> Option<PolicyNet> {
        let mut r = Reader { bytes, pos: 0 };
        if r.take(8)? != [b'C', b'O', b'C', b'P', b'1', 0, 0, 0] {
            return None;
        }
        let (inputs, hidden) = (r.u32()?, r.u32()?);
        let hash: [u8; 32] = r.take(32)?.try_into().ok()?;
        let inv = |v: Vec<f32>| v.iter().map(|s| 1.0 / s).collect::<Vec<_>>();
        let inv_scale = inv(r.f32s(inputs)?);
        let inv_delta_scale = inv(r.f32s(inputs)?);
        let transposed = |r: &mut Reader| -> Option<Vec<f32>> {
            let stored = r.f16s(inputs * hidden)?;
            let mut w = vec![0.0; inputs * hidden];
            for o in 0..hidden {
                for i in 0..inputs {
                    w[i * hidden + o] = stored[o * inputs + i];
                }
            }
            Some(w)
        };
        let a = transposed(&mut r)?;
        let b = transposed(&mut r)?;
        let c = r.f32s(hidden)?;
        let v = r.f32s(hidden)?;
        (r.pos == bytes.len()).then_some(PolicyNet {
            hidden,
            inv_scale,
            inv_delta_scale,
            a,
            b,
            c,
            v,
            hash,
        })
    }

    /// The compiled-in move network, if it was trained for this game's position encoding.
    #[must_use]
    pub fn get(game: &Game) -> Option<&'static PolicyNet> {
        static NET: OnceLock<Option<PolicyNet>> = OnceLock::new();
        NET.get_or_init(|| {
            let net = PolicyNet::parse(POLICY_MODEL)?;
            net.fits(game).then_some(net)
        })
        .as_ref()
    }

    /// A move network read from a file (kept for the whole program: for tests).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn load(path: &std::path::Path, game: &Game) -> Option<&'static PolicyNet> {
        let net = PolicyNet::parse(&std::fs::read(path).ok()?)?;
        net.fits(game).then(|| &*Box::leak(Box::new(net)))
    }

    /// Whether the network was trained with this game's position encoding.
    #[must_use]
    pub fn fits(&self, game: &Game) -> bool {
        let names = feature_names(game).join("\n") + "\n";
        Sha256::digest(names.as_bytes()).as_slice() == self.hash
            && names.lines().count() == self.inv_scale.len()
    }

    /// A score for each move (higher: more worth simulating), from the position before
    /// and what each move changes.
    #[must_use]
    pub fn logits(&self, before: &[u8], deltas: &[Vec<(u16, i16)>]) -> Vec<f64> {
        let h = self.hidden;
        let mut base = self.c.clone();
        for (i, &x) in before.iter().enumerate() {
            if x != 0 {
                let x = f32::from(x) * self.inv_scale[i];
                for (bj, wj) in base.iter_mut().zip(&self.b[i * h..(i + 1) * h]) {
                    *bj += x * wj;
                }
            }
        }
        deltas
            .iter()
            .map(|delta| {
                let mut z = base.clone();
                for &(i, d) in delta {
                    let i = usize::from(i);
                    let d = f32::from(d) * self.inv_delta_scale[i];
                    for (zj, wj) in z.iter_mut().zip(&self.a[i * h..(i + 1) * h]) {
                        *zj += d * wj;
                    }
                }
                f64::from(
                    z.iter()
                        .zip(&self.v)
                        .map(|(zj, vj)| zj.max(0.0) * vj)
                        .sum::<f32>(),
                )
            })
            .collect()
    }
}
