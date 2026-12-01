"""Is the language reusable? Predict messages for unseen objects from a compositional rule.

From the training objects' messages, learn the simplest compositional grammar: each token
position names one attribute (the one it carries most information about), and each value of
that attribute maps to its most frequent token there. Then predict the message of every
held-out object from its attributes and compare with what the speaker actually says.

If the run held no objects out, the same is done leave-one-object-out over all objects.

Baseline: the same procedure after shuffling messages across training objects (the rule
can then only guess token frequencies), averaged over --n-shuffle shuffles.

    python notebooks/compositional_prediction.py runs/split_seed*
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import FIG_DIR, INK, SERIES, _MI, read_lexicon, save


def fit(msgs: np.ndarray, M: np.ndarray, n_tokens: int):
    """Per position: (attribute index, {value: token})."""
    rule = []
    for j in range(msgs.shape[1]):
        a = int(np.argmax([_MI(msgs[:, j], M[:, k]) for k in range(M.shape[1])]))
        table = {}
        for v in np.unique(M[:, a]):
            table[int(v)] = int(np.bincount(msgs[M[:, a] == v, j], minlength=n_tokens).argmax())
        fallback = int(np.bincount(msgs[:, j], minlength=n_tokens).argmax())
        rule.append((a, table, fallback))
    return rule


def predict(rule, M: np.ndarray) -> np.ndarray:
    return np.array([[table.get(int(m[a]), fb) for a, table, fb in rule] for m in M])


def evaluate(msgs, M, train_ids, test_ids, n_tokens):
    """(per-position match rate, whole-message match rate, predictions for test_ids)."""
    if len(test_ids):
        pred = predict(fit(msgs[train_ids], M[train_ids], n_tokens), M[test_ids])
        actual = msgs[test_ids]
    else:   # leave one object out
        pred = np.array([predict(fit(np.delete(msgs, i, 0), np.delete(M, i, 0), n_tokens),
                                 M[i:i + 1])[0] for i in range(len(msgs))])
        actual = msgs
    match = pred == actual
    return match.mean(0), match.all(1).mean(), pred


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--n-shuffle", type=int, default=200)
    p.add_argument("--out", type=Path, default=FIG_DIR / "compositional_prediction.png")
    args = p.parse_args()

    rows = []
    report = []
    rng = np.random.default_rng(0)
    for rd in sorted(args.runs):
        lex = read_lexicon(rd)
        msgs, M, V = lex.messages[-1], lex.meanings, len(lex.tokens)
        pos, whole, pred = evaluate(msgs, M, lex.train_ids, lex.test_ids, V)
        null_pos, null_whole = [], []
        for _ in range(args.n_shuffle):
            sh = msgs.copy()
            pool = lex.train_ids if len(lex.test_ids) else np.arange(len(msgs))
            sh[pool] = msgs[rng.permutation(pool)]
            pp, ww, _ = evaluate(sh, M, lex.train_ids, lex.test_ids, V)
            null_pos.append(pp)
            null_whole.append(ww)
        mode = "held-out" if len(lex.test_ids) else "leave-one-out"
        rows.append((rd.name, mode, pos, whole, np.mean(null_pos, 0), np.mean(null_whole)))

        ids = lex.test_ids if len(lex.test_ids) else np.arange(len(msgs))
        rule = fit(msgs[lex.train_ids], M[lex.train_ids], V) if len(lex.test_ids) else fit(msgs, M, V)
        attrs = list(lex.attributes)
        report.append(f"== {rd.name} ({mode}); rule learned from training objects: " + ", ".join(
            f"pos {j + 1} = {attrs[a]}" for j, (a, _, _) in enumerate(rule)))
        for i, pr in zip(ids, pred):
            act = " ".join(lex.tokens[t] for t in msgs[i])
            prd = " ".join(lex.tokens[t] for t in pr)
            report.append(f"   {lex.objects[i]:<26} said {act:<10} predicted {prd:<10} "
                          f"{'match' if act == prd else ''}")

    L = len(rows[0][2])
    fig, ax = plt.subplots(figsize=(1.7 * len(rows) + 3.5, 4.2), layout="constrained")
    w = 0.8 / (L + 1)
    x = np.arange(len(rows))
    for j in range(L + 1):
        xs = x + (j - L / 2) * w
        vals = [r[2][j] if j < L else r[3] for r in rows]
        nulls = [r[4][j] if j < L else r[5] for r in rows]
        ax.bar(xs, vals, w * 0.9, color=SERIES[j], label=f"position {j + 1}" if j < L
               else "whole message")
        ax.hlines(nulls, xs - w * 0.45, xs + w * 0.45, color=INK, lw=1.5, linestyles="--",
                  label="shuffled baseline" if j == 0 else None)
    ax.set_xticks(x, [f"{r[0]}\n({r[1]})" for r in rows], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of predictions that match")
    ax.set_title("Does a one-attribute-per-position rule, learned on training objects,\n"
                 "predict the messages of unseen objects?", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, args.out)
    plt.close(fig)

    txt = args.out.with_suffix(".txt")
    txt.write_text("\n".join(report) + "\n")
    print(f"wrote {txt}")
    print(f"\n{'run':<26}{'mode':<15}" + "".join(f"{'pos ' + str(j + 1):>8}" for j in range(L))
          + f"{'whole':>8}{'baseline':>10}")
    for name, mode, pos, whole, npos, nwhole in rows:
        print(f"{name:<26}{mode:<15}" + "".join(f"{v:>8.2f}" for v in pos)
              + f"{whole:>8.2f}{nwhole:>10.2f}")


if __name__ == "__main__":
    main()
