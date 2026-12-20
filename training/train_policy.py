"""Trains the move network of the offline AI (see IA-DEEP-LEARNING.md, roadmap step 3).

Input: folders made by the `generate_dataset` test with DATASET_POLICY_RATE > 0
(features.txt, policy.bin). A move is described by what it changes in the encoded
position; the network gives each legal move a score, trained (softmax over the legal moves
of a decision) to pick the move the search chose. Only numpy is needed.

    python training/train_policy.py OUT_DIR DATASET_DIR [DATASET_DIR...]

Output in OUT_DIR: ai-policy.bin (format below), policy-report.md, policy-report.json.

ai-policy.bin (little endian):
  b"COCP1\\0\\0\\0", u32 inputs, u32 hidden, 32 bytes SHA-256 of features.txt,
  f32 x inputs: position scale, f32 x inputs: change scale,
  f16 A (hidden x inputs, row major), f16 B (hidden x inputs), f32 c (hidden), f32 v (hidden).
  logit(move) = v . relu(A . (change / change scale) + B . (position / scale) + c)
"""

import hashlib
import json
import os
import struct
import sys
import time

import numpy as np

BEFORE = np.dtype([("i", "<u2"), ("v", "u1")])
DELTA = np.dtype([("i", "<u2"), ("v", "<i2")])


def load(path):
    """Decisions of one policy.bin, as flat arrays."""
    data = open(path, "rb").read()
    pos = 0
    games, players, chosen, n_moves = [], [], [], []
    b_ptr, b_idx, b_val = [0], [], []
    m_counts, d_idx, d_val = [], [], []
    while pos < len(data):
        game, mv, player, n, ch = struct.unpack_from("<IHBHH", data, pos)
        pos += 11
        (nb,) = struct.unpack_from("<H", data, pos)
        pos += 2
        before = np.frombuffer(data, BEFORE, nb, pos)
        pos += nb * 3
        counts = np.frombuffer(data, "<u2", n, pos).astype(np.int64)
        pos += n * 2
        total = int(counts.sum())
        deltas = np.frombuffer(data, DELTA, total, pos)
        pos += total * 4
        games.append(game)
        players.append(player)
        chosen.append(ch)
        n_moves.append(n)
        b_idx.append(before["i"])
        b_val.append(before["v"])
        b_ptr.append(b_ptr[-1] + nb)
        m_counts.append(counts)
        d_idx.append(deltas["i"])
        d_val.append(deltas["v"])
    return {
        "game": np.array(games),
        "chosen": np.array(chosen),
        "n": np.array(n_moves),
        "b_ptr": np.array(b_ptr),
        "b_idx": np.concatenate(b_idx).astype(np.int64),
        "b_val": np.concatenate(b_val).astype(np.float32),
        "m_counts": np.concatenate(m_counts),
        "d_idx": np.concatenate(d_idx).astype(np.int64),
        "d_val": np.concatenate(d_val).astype(np.float32),
    }


def merge(parts):
    out = {k: [] for k in parts[0]}
    b_off = 0
    for p in parts:
        for k in ("game", "chosen", "n", "b_idx", "b_val", "m_counts", "d_idx", "d_val"):
            out[k].append(p[k])
        out["b_ptr"].append(p["b_ptr"][(0 if b_off == 0 else 1):] + b_off)
        b_off += p["b_ptr"][-1]
    return {k: np.concatenate(v) for k, v in out.items()}


class Data:
    """Index helpers: decisions -> moves -> changed values."""

    def __init__(self, d):
        self.d = d
        self.m_ptr = np.concatenate([[0], np.cumsum(d["n"])])  # decision -> first move
        self.p_ptr = np.concatenate([[0], np.cumsum(d["m_counts"])])  # move -> first pair

    def batch(self, decisions, scale, dscale):
        d = self.d
        # Position values of each decision.
        b_rows, b_cols, b_vals = [], [], []
        for k, j in enumerate(decisions):
            s, e = d["b_ptr"][j], d["b_ptr"][j + 1]
            b_rows.append(np.full(e - s, k))
            b_cols.append(d["b_idx"][s:e])
            b_vals.append(d["b_val"][s:e])
        b_cols = np.concatenate(b_cols)
        before = (np.concatenate(b_rows), b_cols, np.concatenate(b_vals) / scale[b_cols])
        # Moves and their changes.
        moves = np.concatenate([np.arange(self.m_ptr[j], self.m_ptr[j + 1]) for j in decisions])
        owner = np.repeat(np.arange(len(decisions)), d["n"][decisions])
        p_rows, p_cols, p_vals = [], [], []
        for k, m in enumerate(moves):
            s, e = self.p_ptr[m], self.p_ptr[m + 1]
            p_rows.append(np.full(e - s, k))
            p_cols.append(d["d_idx"][s:e])
            p_vals.append(d["d_val"][s:e])
        p_cols = np.concatenate(p_cols)
        change = (np.concatenate(p_rows), p_cols, np.concatenate(p_vals) / dscale[p_cols])
        starts = np.concatenate([[0], np.cumsum(d["n"][decisions])[:-1]])
        target = starts + d["chosen"][decisions]
        return before, change, owner, starts, target, len(moves)


def sparse_mul(rows, cols, vals, w_t, n_rows):
    """(sparse n_rows x inputs) @ w_t (inputs x hidden)."""
    out = np.zeros((n_rows, w_t.shape[1]), dtype=np.float32)
    np.add.at(out, rows, w_t[cols] * vals[:, None])
    return out


def sparse_grad(rows, cols, vals, grad_out, shape):
    g = np.zeros(shape, dtype=np.float32)
    np.add.at(g, cols, grad_out[rows] * vals[:, None])
    return g


def forward(params, before, change, owner, n_dec, n_moves):
    a_t, b_t, c, v = params
    hb = sparse_mul(*before, b_t, n_dec)
    hd = sparse_mul(*change, a_t, n_moves)
    z = hd + hb[owner] + c
    r = np.maximum(z, 0)
    return r @ v, (hb, z, r)


def segment_softmax(logits, owner, n_dec):
    mx = np.full(n_dec, -np.inf, dtype=np.float32)
    np.maximum.at(mx, owner, logits)
    e = np.exp(logits - mx[owner])
    s = np.zeros(n_dec, dtype=np.float32)
    np.add.at(s, owner, e)
    return e / s[owner]


def evaluate(params, data, decisions, scale, dscale, ks=(1, 3, 12)):
    hits = {k: 0 for k in ks}
    base = {k: 0 for k in ks}
    loss = 0.0
    for i in range(0, len(decisions), 512):
        dec = decisions[i : i + 512]
        before, change, owner, starts, target, n_moves = data.batch(dec, scale, dscale)
        logits, _ = forward(params, before, change, owner, len(dec), n_moves)
        p = segment_softmax(logits, owner, len(dec))
        loss -= float(np.sum(np.log(p[target] + 1e-9)))
        for k_dec, (s, t) in enumerate(zip(starts, target)):
            n = data.d["n"][dec[k_dec]]
            order = np.argsort(-logits[s : s + n], kind="stable")
            rank = int(np.nonzero(order == t - s)[0][0])
            for k in ks:
                hits[k] += rank < k
                # Value network order: the order of the record.
                base[k] += (t - s) < k
    n = len(decisions)
    return {
        "loss": round(loss / n, 4),
        "network": {k: round(hits[k] / n, 4) for k in ks},
        "value_order": {k: round(base[k] / n, 4) for k in ks},
    }


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out_dir, dirs = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    features_raw = open(os.path.join(dirs[0], "features.txt"), "rb").read()
    inputs = len(features_raw.decode().splitlines())
    start = time.time()
    data = Data(merge([load(os.path.join(d, "policy.bin")) for d in dirs]))
    d = data.d
    n_dec = len(d["n"])
    print(f"{n_dec} decisions, {int(d['n'].sum())} moves, loaded in {time.time() - start:.0f} s")
    h = (d["game"] * 2654435761) % 10
    train, val, test = (np.nonzero(m)[0] for m in (h >= 2, h == 1, h == 0))
    scale = np.ones(inputs, dtype=np.float32)
    np.maximum.at(scale, d["b_idx"], d["b_val"])
    dscale = np.ones(inputs, dtype=np.float32)
    np.maximum.at(dscale, d["d_idx"], np.abs(d["d_val"]))

    hidden = 64
    rng = np.random.default_rng(1)
    params = [
        (rng.standard_normal((inputs, hidden)) * 0.05).astype(np.float32),
        (rng.standard_normal((inputs, hidden)) * 0.05).astype(np.float32),
        np.zeros(hidden, dtype=np.float32),
        (rng.standard_normal(hidden) * 0.1).astype(np.float32),
    ]
    m = [np.zeros_like(p) for p in params]
    s2 = [np.zeros_like(p) for p in params]
    lr, decay, batch, step = 1e-3, 1e-4, 128, 0
    best = (float("inf"), None)
    lines = []
    for epoch in range(int(os.environ.get("EPOCHS", "8"))):
        t0 = time.time()
        order = rng.permutation(train)
        for i in range(0, len(order), batch):
            dec = order[i : i + batch]
            before, change, owner, starts, target, n_moves = data.batch(dec, scale, dscale)
            logits, (hb, z, r) = forward(params, before, change, owner, len(dec), n_moves)
            p = segment_softmax(logits, owner, len(dec))
            g = p.copy()
            g[target] -= 1.0
            g /= len(dec)
            a_t, b_t, c, v = params
            gv = r.T @ g
            gz = np.outer(g, v) * (z > 0)
            gc = gz.sum(axis=0)
            ghb = np.zeros((len(dec), hidden), dtype=np.float32)
            np.add.at(ghb, owner, gz)
            ga = sparse_grad(*change, gz, a_t.shape)
            gb = sparse_grad(*before, ghb, b_t.shape)
            step += 1
            for k, (pa, gr) in enumerate(zip(params, [ga, gb, gc, gv])):
                gr = gr + decay * pa
                m[k] = 0.9 * m[k] + 0.1 * gr
                s2[k] = 0.999 * s2[k] + 0.001 * gr * gr
                pa -= lr * (m[k] / (1 - 0.9**step)) / (np.sqrt(s2[k] / (1 - 0.999**step)) + 1e-8)
        res = evaluate(params, data, val, scale, dscale)
        line = f"epoch {epoch + 1}: validation {res} ({time.time() - t0:.0f} s)"
        print(line, flush=True)
        lines.append(line)
        if res["loss"] < best[0] - 1e-4:
            best = (res["loss"], [p.copy() for p in params])
        else:
            break
        lr *= 0.7
    params = best[1]
    report = evaluate(params, data, test, scale, dscale)
    report["decisions"] = n_dec
    report["average_moves"] = round(float(d["n"].mean()), 1)
    with open(os.path.join(out_dir, "ai-policy.bin"), "wb") as f:
        f.write(b"COCP1\0\0\0")
        f.write(struct.pack("<2I", inputs, hidden))
        f.write(hashlib.sha256(features_raw).digest())
        f.write(scale.astype("<f4").tobytes())
        f.write(dscale.astype("<f4").tobytes())
        f.write(params[0].T.astype("<f2").tobytes())
        f.write(params[1].T.astype("<f2").tobytes())
        f.write(params[2].astype("<f4").tobytes())
        f.write(params[3].astype("<f4").tobytes())
    json.dump(report, open(os.path.join(out_dir, "policy-report.json"), "w"), indent=2)
    md = [
        "## Réseau des coups : résultats",
        "",
        f"{n_dec} décisions, {report['average_moves']} coups légaux en moyenne. Mesures sur"
        " 10 % des parties, jamais vues à l'entraînement : part des décisions où le coup"
        " choisi par la recherche est parmi les k premiers.",
        "",
        "| k | Réseau des coups | Ordre actuel (réseau d'évaluation) |",
        "|---|---|---|",
    ]
    for k in report["network"]:
        md.append(
            f"| {k} | {report['network'][k]:.1%} | {report['value_order'][k]:.1%} |"
        )
    md += ["", "```", *lines, "```", ""]
    open(os.path.join(out_dir, "policy-report.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
