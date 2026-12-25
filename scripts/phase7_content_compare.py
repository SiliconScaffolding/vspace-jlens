#!/usr/bin/env python3
"""📚 A2, exploratory: does a nudge lift its own stories' words as much as it lifts the feeling word?
Also poctobot's ask: the same 'is it specific' score for the 4 things as for the 6 feelings."""
import glob, itertools, json
import numpy as np
from phase7_analyze import EMO, CON
def D(M):
    n = len(M); C = M - M.mean(0); P = np.array(list(itertools.permutations(range(n))))
    d = C[np.arange(n), P].sum(1); s = d / n - (C.sum() - d) / (n * n - n)
    return s[0], (s >= s[0] - 1e-12).mean()
for p in sorted(glob.glob("../results/phase7_raw_*.json")):
    m = json.load(open(p)); q = p.replace("_raw_", "_content_")
    def grid(path, fam, names):
        j = json.load(open(path)); z = np.load(path[:-5] + ".npz"); ix = {n: i for i, n in enumerate(j["primary"]["names"])}
        S = z["primary/dlog"][:, 4].mean((2, 3)); c = [j["lexicon_order"].index(n) for n in names]
        return [S[[ix[fam + n] for n in names]][:, v][:, c].astype(float) for v in (0, 2)]
    print("\n==", m["model"])
    for fam, names, lab in (("emo:", EMO, "feelings"), ("con:", CON, "things")):
        a, r = grid(p, fam, names)
        line = f"{lab:9s} own NAME words: actual {np.diag(a).mean():.3f} computed {np.diag(r).mean():.3f}  D {D(r)[0]:.3f} (p {D(r)[1]:.4f})"
        try:
            a2, r2 = grid(q, fam, names)
            line += f" | own STORY words: actual {np.diag(a2).mean():.3f} computed {np.diag(r2).mean():.3f}  D {D(r2)[0]:.3f} (p {D(r2)[1]:.4f})"
            line += "\n          story words, computed, each: " + str(dict(zip(names, np.diag(r2).round(2).tolist())))
        except FileNotFoundError: pass
        print(line)
