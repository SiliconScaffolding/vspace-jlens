#!/usr/bin/env python3
"""👉 Exploratory pokes at the Phase 7 hits, written AFTER seeing the verdicts. None of these is a verdict.
They ask: does the result lean on one carrier, one layer, one word list? And is it special to feelings at all,
or does nudging toward "ocean" do exactly the same thing?"""
import json, sys
import numpy as np
from phase7_analyze import EMO, CON, specificity
for p in sys.argv[1:]:
    m = json.load(open(p)); z = np.load(p[:-5] + ".npz"); s = m["primary"]
    ix = {n: i for i, n in enumerate(s["names"])}; lex = m["lexicon_order"]
    d, E = z["primary/dlog"], [ix[f"emo:{e}"] for e in EMO]; C = [ix[f"con:{c}"] for c in CON]
    ce, cc = [lex.index(e) for e in EMO], [lex.index(c) for c in CON]
    mat = lambda v, L=slice(None), K=slice(None), a=4: d[E, a, v][:, L][:, :, K].mean((1, 2))[:, ce].astype(float)
    print("\n==", m["model"], "lens", m["lens"], m["lens_n_prompts"], "prompts; nudge L", s["inject_layer"], "read", s["read_layers"][0], s["read_layers"][-1])
    print("D by dose (perp):", [round(specificity(mat(2, a=a))["D"], 3) for a in range(1, 5)])
    nl, nc = d.shape[3], d.shape[4]
    lo = [specificity(mat(2, K=[k for k in range(nc) if k != j]))["D"] for j in range(nc)]
    print("leave one carrier out: D from %.3f to %.3f" % (min(lo), max(lo)))
    each = [specificity(mat(2, K=[j])) for j in range(nc)]
    print("carriers that show it alone (p<=.05): %d of %d" % (sum(e["D"] > 0 and e["p_exact"] <= .05 for e in each), nc))
    print("D by layer (perp):", [round(specificity(mat(2, L=[l]))["D"], 3) for l in range(nl)])
    print("drop one emotion, smallest diag-minus-off:", round(min(
        (lambda M: np.diag(M).mean() - M[~np.eye(5, dtype=bool)].mean())(
            (lambda M: M - M.mean(0))(np.delete(np.delete(mat(2), j, 0), j, 1))) for j in range(6)), 3))
    S = d[:, 4].mean((2, 3))
    for v, n in enumerate(m["variants"]):
        print(f"{n:7s} own word list: feelings {np.mean([S[i, v, c] for i, c in zip(E, ce)]):.3f}  things {np.mean([S[i, v, c] for i, c in zip(C, cc)]):.3f}")
    print("share computed (perp/actual): feelings %.2f things %.2f" % tuple(np.mean([S[i, 2, c] for i, c in zip(a, b)]) / np.mean([S[i, 0, c] for i, c in zip(a, b)]) for a, b in ((E, ce), (C, cc))))
    dp = z["primary/dprob"]
    print("raw probability change, own list:", {e: float(f"{dp[i, 4, 0, c]:.1e}") for e, i, c in zip(EMO, E, ce)})
    M = np.array(specificity(mat(2))["matrix_column_centered"]); print(M.round(2))
    print("kl max %.3f, nll rise max %.1f%%" % (z["primary/kl"].mean(-1)[E, 4].max(), 100 * (z["primary/nll"][E, 4] / z["primary/nll"][E, 0] - 1).max()))
