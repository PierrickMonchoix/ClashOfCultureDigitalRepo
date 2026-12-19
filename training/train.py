"""Trains the position judging network of the offline AI and compares it with the
current evaluation of the "tres difficile" AI (see IA-DEEP-LEARNING.md).

Input: a folder made by the `generate_dataset` test (features.txt, positions.bin,
positions.csv). Only numpy is needed: the network is small enough for a processor.

    python training/train.py DATASET_DIR OUT_DIR [--epochs 15] [--hidden 256,128]

Output in OUT_DIR:
- ai-value.bin: the network (format below), read by the Rust engine at step 3.
- report.md, report.json: accuracy of the network and of the current evaluation, on games
  never seen during training.

The target is the final outcome of the game (win 1, draw 0.5, loss 0) for the player whose
point of view is encoded, and, as a second output, the final points difference.

ai-value.bin (little endian):
  b"COCV1\\0\\0\\0", u32 inputs, u32 hidden1, u32 hidden2, u32 outputs,
  32 bytes: SHA-256 of features.txt (the network refuses other encodings),
  f32 x inputs: input scale (the network reads value / scale),
  then for each layer: f16 weights (outputs x inputs, row major), f32 biases.
  Hidden layers use ReLU. Output 0: win logit (sigmoid -> probability), output 1: final
  points difference / 10.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import struct
import sys
import time

import numpy as np

VP_SCALE = 10.0


def load(dataset):
    with open(os.path.join(dataset, "features.txt"), "rb") as f:
        features_raw = f.read()
    names = features_raw.decode().splitlines()
    with open(os.path.join(dataset, "positions.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    n, k = len(rows), len(names)
    path = os.path.join(dataset, "positions.bin")
    if os.path.getsize(path) != n * k:
        sys.exit(f"positions.bin: {os.path.getsize(path)} bytes, expected {n} x {k}")
    x = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, k))
    meta = {
        "game": np.array([int(r["game"]) for r in rows]),
        "age": np.array([int(r["age"]) for r in rows]),
        "level": np.array([r["level"] for r in rows]),
        "opp_level": np.array([r["opp_level"] for r in rows]),
        "outcome": np.array([float(r["outcome"]) for r in rows], dtype=np.float32),
        "vp_diff": np.array([float(r["vp_diff"]) for r in rows], dtype=np.float32),
        "strength": np.array([float(r["strength_diff"]) for r in rows], dtype=np.float32),
    }
    return names, hashlib.sha256(features_raw).digest(), x, meta


def split(games):
    """Split by game (both points of view and all positions of a game stay together)."""
    h = (games * 2654435761) % 10
    return h >= 2, h == 1, h == 0  # train 80 %, validation 10 %, test 10 %


class Net:
    def __init__(self, sizes, rng):
        self.w = [
            (rng.standard_normal((o, i)) * math.sqrt(2.0 / i)).astype(np.float32)
            for i, o in zip(sizes[:-1], sizes[1:])
        ]
        self.b = [np.zeros(o, dtype=np.float32) for o in sizes[1:]]

    def params(self):
        return self.w + self.b

    def forward(self, x):
        acts = [x]
        for j, (w, b) in enumerate(zip(self.w, self.b)):
            z = acts[-1] @ w.T + b
            acts.append(np.maximum(z, 0) if j < len(self.w) - 1 else z)
        return acts

    def predict(self, x, batch=4096):
        return np.concatenate(
            [self.forward(x[i : i + batch])[-1] for i in range(0, len(x), batch)]
        )


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train(net, xs, ys, vps, xv, yv, vpv, epochs, lr, batch, rng, log, decay):
    params = net.params()
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    best = (float("inf"), None)
    patience = 0
    n = len(ys)
    for epoch in range(epochs):
        start = time.time()
        order = rng.permutation(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = np.sort(order[i : i + batch])
            x = xs(idx)
            y, vp = ys[idx], vps[idx]
            acts = net.forward(x)
            out = acts[-1]
            p = sigmoid(out[:, 0])
            # Loss: cross entropy on the outcome + 0.5 x squared error on the points.
            total += float(
                -np.sum(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7))
            )
            grad = np.empty_like(out)
            grad[:, 0] = (p - y) / len(idx)
            grad[:, 1] = (out[:, 1] - vp) / len(idx)
            gw, gb = [], []
            for j in reversed(range(len(net.w))):
                gw.insert(0, grad.T @ acts[j])
                gb.insert(0, grad.sum(axis=0))
                if j > 0:
                    grad = (grad @ net.w[j]) * (acts[j] > 0)
            step += 1
            for k, (pa, g) in enumerate(zip(params, gw + gb)):
                if k < len(net.w):
                    g = g + decay * pa  # weight decay against overfitting
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                mh = m[k] / (1 - 0.9**step)
                vh = v[k] / (1 - 0.999**step)
                pa -= lr * mh / (np.sqrt(vh) + 1e-8)
        val = log_loss(sigmoid(net.predict(xv)[:, 0]), yv)
        log(
            f"epoch {epoch + 1}: train loss {total / n:.4f}, validation loss {val:.4f}"
            f" ({time.time() - start:.0f} s)"
        )
        if val < best[0] - 1e-4:
            best = (val, [p.copy() for p in params])
            patience = 0
        else:
            patience += 1
            if patience >= 3:
                break
        lr *= 0.8
    for pa, saved in zip(params, best[1]):
        pa[...] = saved


def log_loss(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def metrics(p, y):
    decisive = y != 0.5
    return {
        "rows": int(len(y)),
        "log_loss": round(log_loss(p, y), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "accuracy": round(float(np.mean((p[decisive] > 0.5) == (y[decisive] == 1))), 4),
    }


def fit_logistic(s, y, iters=200):
    """Win probability from the current evaluation: sigmoid(a * strength_diff + b)."""
    a, b = 0.1, 0.0
    for _ in range(iters):
        p = sigmoid(a * s + b)
        ga, gb = np.mean((p - y) * s), np.mean(p - y)
        w = p * (1 - p)
        haa, hab, hbb = np.mean(w * s * s), np.mean(w * s), np.mean(w)
        det = haa * hbb - hab * hab + 1e-12
        a -= (hbb * ga - hab * gb) / det
        b -= (haa * gb - hab * ga) / det
    return a, b


def write_model(path, net, scale, features_hash):
    with open(path, "wb") as f:
        sizes = [net.w[0].shape[1]] + [w.shape[0] for w in net.w]
        f.write(b"COCV1\0\0\0")
        f.write(struct.pack("<4I", *sizes))
        f.write(features_hash)
        f.write(scale.astype("<f4").tobytes())
        for w, b in zip(net.w, net.b):
            f.write(w.astype("<f2").tobytes())
            f.write(b.astype("<f4").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=15)
    # First run (256,128, lr 1e-3, decay 1e-5): best after 1 epoch, then overfitting
    # (positions of a same game look alike): smaller, slower and more regularized.
    ap.add_argument("--hidden", default="128,64")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--decay", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    rng = np.random.default_rng(args.seed)
    names, features_hash, x, meta = load(args.dataset)
    tr, va, te = split(meta["game"])
    y, vp = meta["outcome"], meta["vp_diff"] / VP_SCALE
    log(
        f"{len(y)} rows from {len(set(meta['game']))} games, {len(names)} features;"
        f" train {tr.sum()}, validation {va.sum()}, test {te.sum()}"
    )
    tr_idx, va_idx, te_idx = (np.nonzero(m)[0] for m in (tr, va, te))
    # Each feature is divided by its largest training value (at least 1).
    scale = np.ones(len(names), dtype=np.float32)
    for i in range(0, len(tr_idx), 50000):
        scale = np.maximum(scale, x[tr_idx[i : i + 50000]].max(axis=0))
    inv = (1.0 / scale).astype(np.float32)

    def rows(idx):
        return x[idx].astype(np.float32) * inv

    xv, xt = rows(va_idx), rows(te_idx)
    hidden = [int(h) for h in args.hidden.split(",")]
    net = Net([len(names)] + hidden + [2], rng)
    train(
        net,
        lambda i: rows(tr_idx[i]),
        y[tr_idx],
        vp[tr_idx],
        xv,
        y[va_idx],
        vp[va_idx],
        args.epochs,
        args.lr,
        args.batch,
        rng,
        log,
        args.decay,
    )

    # Comparison on the test games.
    out = net.predict(xt)
    p_net = sigmoid(out[:, 0])
    yt = y[te_idx]
    # The current evaluation turned into a win probability, fitted on the training games
    # for each age (a lead of one point means more at the end of the game): a fair rival.
    ages = meta["age"][te_idx]
    coef = {}
    for age in set(meta["age"]):
        m = meta["age"][tr_idx] == age
        coef[age] = fit_logistic(meta["strength"][tr_idx][m], y[tr_idx][m]) if m.any() else (0, 0)
    ca = np.array([coef[g][0] for g in ages], dtype=np.float32)
    cb = np.array([coef[g][1] for g in ages], dtype=np.float32)
    p_formula = sigmoid(ca * meta["strength"][te_idx] + cb)
    report = {
        "rows": int(len(y)),
        "games": len(set(meta["game"])),
        "features": len(names),
        "hidden": hidden,
        "network": metrics(p_net, yt),
        "current_evaluation": metrics(p_formula, yt),
        "points_error_network": round(
            float(np.mean(np.abs(out[:, 1] - vp[te_idx])) * VP_SCALE), 2
        ),
        "by_age": {},
    }
    for age in sorted(set(ages)):
        m = ages == age
        report["by_age"][int(age)] = {
            "network": metrics(p_net[m], yt[m]),
            "current_evaluation": metrics(p_formula[m], yt[m]),
        }

    # How much each judge values buying an advance with 2 resources (ideas, else food),
    # in win probability. A judge that only counts points values it highly at all times.
    col = {n: i for i, n in enumerate(names)}
    adv = [i for n, i in col.items() if n.startswith("me advance ")]
    raw = x[te_idx].astype(np.float32)
    has_free = (raw[:, adv] == 0).any(axis=1)
    can_pay = (raw[:, col["me ideas"]] + raw[:, col["me food"]]) >= 2
    sel = np.nonzero(has_free & can_pay)[0]
    bought = raw[sel].copy()
    for r in range(len(sel)):
        free = [i for i in adv if bought[r, i] == 0]
        bought[r, free[0]] = 1
        for c in ("me vp x2 advances", "me vp x2 total"):
            bought[r, col[c]] += 2
        for c, cost in (("me ideas", 2), ("me food", 2)):
            take = min(cost, bought[r, col[c]])
            bought[r, col[c]] -= take
            if take == cost:
                break
    d_net = sigmoid(net.predict(bought * inv)[:, 0]) - p_net[sel]
    # Current evaluation: +1 point (10), +1 advance (1), -2 resources (0.4 each), / 10.
    d_strength = (10 + 1 - 0.8) / 10
    d_formula = (
        sigmoid(ca[sel] * (meta["strength"][te_idx][sel] + d_strength) + cb[sel]) - p_formula[sel]
    )
    report["advance_value"] = {"positions": int(len(sel))}
    sel_ages = ages[sel]
    for age in sorted(set(sel_ages)):
        m = sel_ages == age
        report["advance_value"][int(age)] = {
            "network": round(float(np.mean(d_net[m])), 4),
            "current_evaluation": round(float(np.mean(d_formula[m])), 4),
        }

    write_model(os.path.join(args.out, "ai-value.bin"), net, scale, features_hash)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write(markdown(report, lines))
    print(markdown(report, []))


def markdown(r, lines):
    n, c = r["network"], r["current_evaluation"]
    out = [
        "## Réseau d'évaluation : résultats",
        "",
        f"{r['rows']} lignes, {r['games']} parties, {r['features']} entrées, couches cachées"
        f" {r['hidden']}. Mesures sur 10 % des parties, jamais vues à l'entraînement.",
        "",
        "| Juge | Perte log (plus bas = mieux) | Brier | Bon gagnant prédit |",
        "|---|---|---|---|",
        f"| Réseau | {n['log_loss']} | {n['brier']} | {n['accuracy']:.1%} |",
        f"| Évaluation actuelle (Très difficile) | {c['log_loss']} | {c['brier']}"
        f" | {c['accuracy']:.1%} |",
        "",
        f"Erreur moyenne du réseau sur l'écart de points final : {r['points_error_network']}",
        "",
        "| Âge | Réseau : bon gagnant | Actuelle : bon gagnant | Lignes |",
        "|---|---|---|---|",
    ]
    for age, m in r["by_age"].items():
        out.append(
            f"| {age} | {m['network']['accuracy']:.1%} |"
            f" {m['current_evaluation']['accuracy']:.1%} | {m['network']['rows']} |"
        )
    out += [
        "",
        "Valeur d'une avance achetée avec 2 ressources, en points de probabilité de victoire :",
        "",
        "| Âge | Réseau | Évaluation actuelle |",
        "|---|---|---|",
    ]
    for age, m in r["advance_value"].items():
        if age != "positions":
            out.append(
                f"| {age} | {m['network'] * 100:+.1f} | {m['current_evaluation'] * 100:+.1f} |"
            )
    if lines:
        out += ["", "```", *lines, "```"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
