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

use crate::ai_features::{encode, feature_names};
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
        let names = feature_names(game).join("\n") + "\n";
        Sha256::digest(names.as_bytes()).as_slice() == self.hash
            && names.lines().count() == self.inv_scale.len()
    }

    /// Probability that `player` wins, from the position alone.
    #[must_use]
    pub fn win_probability(&self, game: &Game, player: usize) -> f64 {
        let x = encode(game, player);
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
