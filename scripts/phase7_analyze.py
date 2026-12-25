#!/usr/bin/env python3
"""⚖️ Phase 7 verdicts, from the saved numbers only. No model is loaded here.

Every rule is copied from PREREG_PHASE7_2026-12-24.md §5, §8, §9 and was written BEFORE any Phase 7 number
existed. It can say yes, it can say no, and "everything nice went up, nothing was specific" has its own line.

Usage:  python phase7_analyze.py results/phase7_raw_<model>.json [more...]
        python phase7_analyze.py --selftest
"""
import itertools
import json
import sys

import numpy as np

EMO = ["joyful", "calm", "curious", "grateful", "affectionate", "proud"]
CON = ["ocean", "library", "bicycle", "clock"]
NLL_LIMIT, KL_LIMIT, COV_PASS, MIN_RHO, NEED = 0.10, 1.0, 0.90, 0.8, 4
PERMS = np.array(list(itertools.permutations(range(6))))


def rho(y):
    """Spearman of y against its own order (doses are already rising)."""
    y = np.asarray(y, float)
    if len(y) < 3 or np.ptp(y) == 0:
        return 0.0
    r = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(np.arange(len(y)), r)[0, 1])


def specificity(M):
    """M[steered, read]. Column-center, then diagonal vs the rest, against every one of the 720 relabelings."""
    C = M - M.mean(0, keepdims=True)
    total = C.sum()
    diag = C[np.arange(6), PERMS].sum(1)
    D = diag / 6 - (total - diag) / 30
    row_off = (C.sum(1) - np.diag(C)) / 5
    wins = int((np.diag(C) > row_off).sum())
    return {"D": float(D[0]), "p_exact": float((D >= D[0] - 1e-12).mean()), "rows_diag_above_off": wins,
            "matrix_column_centered": C.round(4).tolist(), "matrix_raw": M.round(4).tolist()}


def analyze(meta, z, site="primary"):
    names = meta[site]["names"]
    ix = {n: i for i, n in enumerate(names)}
    fam = lambda f: np.array([i for n, i in ix.items() if n.startswith(f + ":")])
    lex = meta["lexicon_order"]
    doses = np.array(meta["doses"])
    S = z[f"{site}/dlog"].mean((3, 4))                      # [direction, dose, variant, word list]
    act, direct, perp = S[:, :, 0], S[:, :, 1], S[:, :, 2]
    res = act - direct
    nll, kl = z[f"{site}/nll"], z[f"{site}/kl"].mean(-1)
    mjsd = z[f"{site}/jsd"][:, :, 1].mean((2, 3))
    fjsd = z[f"{site}/jsd"][:, :, 0].mean((2, 3))

    ok = (nll <= nll[:, :1] * (1 + NLL_LIMIT)) & (kl <= KL_LIMIT)
    emo, cov, shuf, con = fam("emo"), fam("cov"), fam("shuf"), fam("con")
    good = [a for a in range(1, len(doses)) if ok[emo, a].all() and ok[cov, a].mean() >= COV_PASS]
    out = {"model": meta.get("model"), "site": site, "alpha_star": float(doses[max(good)]) if good else None,
           "guardrail_pass_by_dose": {str(doses[a]): {"targets": int(ok[emo, a].sum()), "cov": float(ok[cov, a].mean())}
                                      for a in range(1, len(doses))}}
    if not good:
        out["verdict"] = "NO SAFE DOSE: nothing tested"
        return out
    A = max(good)
    upto = list(range(A + 1))

    def bars(score, col):
        return {"cov_q95": float(np.quantile(score[cov, A, col], .95)),
                "shuf_q95": float(np.quantile(score[shuf, A, col], .95))}

    def beats(v, b):
        return bool(v > b["cov_q95"] and v > b["shuf_q95"])

    # 🚦 G0: does nudging toward "ocean" show up as ocean? If not, we can't read this model at all.
    self_con = np.array([[act[ix[f"con:{c}"], a, lex.index(c)] for a in upto] for c in CON]).mean(0)
    ctl = lambda f: float(np.quantile(act[f][:, A][:, [lex.index(c) for c in CON]].mean(1), .95))
    g0 = {"mean_self": float(self_con[-1]), "cov_q95": ctl(cov), "shuf_q95": ctl(shuf), "rho": rho(self_con)}
    g0["PASS"] = bool(g0["mean_self"] > g0["cov_q95"] and g0["mean_self"] > g0["shuf_q95"] and g0["rho"] >= MIN_RHO)
    out["G0"] = g0
    out["G0_concept_table"] = {c: {k: round(float(v[ix[f"con:{c}"], A, lex.index(c)]), 4)
                                   for k, v in [("actual", act), ("direct", direct), ("res", res), ("perp", perp)]}
                               for c in CON}

    cols = [lex.index(e) for e in EMO]
    mat = lambda s: s[emo][:, A][:, cols].astype(float)
    out["H7.1"] = specificity(mat(perp))
    h = out["H7.1"]
    h["passes_before_holm"] = bool(h["D"] > 0 and h["p_exact"] <= .05 and h["rows_diag_above_off"] >= NEED)
    out["H7.1_on_S_res"] = specificity(mat(res))
    out["H7.1_on_S_actual"] = specificity(mat(act))
    out["H7.1_on_S_direct"] = specificity(mat(direct))

    rows, n_act, n_comp = {}, 0, 0
    for e in EMO:
        i, c = ix[f"emo:{e}"], lex.index(e)
        r = {k: round(float(s[i, A, c]), 4) for k, s in [("actual", act), ("direct", direct), ("res", res), ("perp", perp)]}
        r["actual_beats"] = beats(act[i, A, c], bars(act, c))
        r["res_beats"] = bool(res[i, A, c] > 0 and beats(res[i, A, c], bars(res, c)))
        r["perp_beats"] = bool(perp[i, A, c] > 0 and beats(perp[i, A, c], bars(perp, c)))
        n_act += r["actual_beats"]
        n_comp += r["res_beats"] and r["perp_beats"]
        rows[e] = r
    out["H7.2"] = {"targets": rows, "n_actual_beats": int(n_act), "n_beyond_direct": int(n_comp),
                   "SUPPORTED": bool(n_comp >= NEED),
                   "pass_through_only": bool(n_act >= NEED and n_comp < NEED)}

    jb = {"cov_q95": float(np.quantile(mjsd[cov, A], .95)), "shuf_q95": float(np.quantile(mjsd[shuf, A], .95))}
    jr = {e: {"masked_jsd": float(mjsd[ix[f"emo:{e}"], A]), "beats": beats(mjsd[ix[f"emo:{e}"], A], jb),
              "rho": rho(mjsd[ix[f"emo:{e}"], upto])} for e in EMO}
    out["H7.3"] = {"bars": jb, "targets": jr,
                   "SUPPORTED": bool(sum(v["beats"] and v["rho"] >= MIN_RHO for v in jr.values()) >= NEED)}
    # H7.4 (Amendment A2, Lumen's pattern): is more of the change COMPUTED for feelings than for things?
    frac = []
    for n in EMO + CON:
        i, c = ix[("emo:" if n in EMO else "con:") + n], lex.index(n)
        frac.append(float(res[i, A, c] / act[i, A, c]) if act[i, A, c] > 0 else None)
    h4 = {"computed_share": dict(zip(EMO + CON, frac))}
    if None not in frac:
        f = np.array(frac)
        null = np.array([np.delete(f, c).mean() - f[list(c)].mean() for c in itertools.combinations(range(10), 4)])
        h4["diff"] = float(f[:6].mean() - f[6:].mean())
        h4["p_exact"] = float((null >= h4["diff"] - 1e-9).mean())
    out["H7.4"] = h4
    m = ix["meanpos"]
    out["exploratory_meanpos"] = {"perp": {e: round(float(perp[m, A, lex.index(e)]), 4) for e in EMO},
                                  "actual": {e: round(float(act[m, A, lex.index(e)]), 4) for e in EMO},
                                  "masked_jsd": float(mjsd[m, A]), "full_jsd": float(fjsd[m, A])}
    return out


def holm(rows):
    """Across the models that passed G0: smallest p first, against .05/k, .05/(k-1), ..."""
    v = sorted((r for r in rows if r.get("G0", {}).get("PASS")), key=lambda r: r["H7.1"]["p_exact"])
    alive = True
    for k, r in enumerate(v):
        alive = alive and r["H7.1"]["p_exact"] <= .05 / (len(v) - k)
        r["H7.1"]["SUPPORTED"] = bool(alive and r["H7.1"]["passes_before_holm"])
    return v


def selftest():
    """Make fake worlds where we KNOW the answer, and check that the rules find it."""
    rng = np.random.default_rng(0)
    names = [f"emo:{e}" for e in EMO] + ["meanpos"] + [f"con:{c}" for c in CON] + [f"iso:{i}" for i in range(20)] \
        + [f"cov:{i}" for i in range(20)] + [f"shuf:{p}.{k}" for p in range(20) for k in range(6)]
    meta = {"model": "fake", "lexicon_order": EMO + CON, "doses": [0, .02, .04, .06, .08], "primary": {"names": names}}
    dose = np.arange(5) / 4

    def world(specific, general, computed):
        n = len(names)
        d = rng.normal(0, .02, (n, 5, 3, 3, 4, 10)) * dose[None, :, None, None, None, None]
        gate = np.array([1, 1 - computed, computed])        # how much lands in actual / direct / perp
        for i, nm in enumerate(names):
            f, _, w = nm.partition(":")
            for v in range(3):
                lift = gate[v] * dose[:, None, None]
                if f in ("emo", "shuf") or nm == "meanpos":
                    d[i, :, v, :, :, :6] += general * lift[..., None]
                if f in ("emo", "con"):
                    d[i, :, v, :, :, (EMO + CON).index(w)] += (specific if f == "emo" else 1.0) * lift
        j = np.abs(rng.normal(0, .001, (n, 5, 2, 3, 4))) * dose[None, :, None, None, None]
        return {"primary/dlog": d, "primary/nll": np.ones((n, 5)), "primary/kl": np.zeros((n, 5, 4)), "primary/jsd": j}

    for label, args, want in [("specific and computed", (1, 1, .6), (True, True)),
                              ("only 'everything nice went up'", (0, 1, .6), (False, False)),
                              ("specific, but only passing straight through", (1, 1, 0), (False, False)),
                              ("nothing at all", (0, 0, .6), (False, False))]:
        r = analyze(meta, world(*args))
        holm([r])
        got = (r["H7.1"]["SUPPORTED"], r["H7.2"]["SUPPORTED"])
        print(f"{label}: H7.1 {got[0]} (p={r['H7.1']['p_exact']:.4f}) H7.2 {got[1]} "
              f"pass-through-only {r['H7.2']['pass_through_only']}")
        assert r["G0"]["PASS"] and got == want, (label, got, want)
        if "straight" in label:
            assert r["H7.2"]["pass_through_only"]
    print("✅ selftest passed")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    rows, second = [], []
    for p in sys.argv[1:]:
        meta = json.load(open(p, encoding="utf-8"))
        z = np.load(p[:-5] + ".npz")
        rows.append(analyze(meta, z))
        second.append(analyze(meta, z, "bandstart"))
    holm(rows)
    for r, s, p in zip(rows, second, sys.argv[1:]):
        json.dump({"primary": r, "exploratory_bandstart": s}, open(p.replace("phase7_raw_", "phase7_verdict_"), "w"), indent=1)
        print(f"\n== {r['model']}  dose {r['alpha_star']}")
        if "G0" not in r:
            print(r["verdict"])
            continue
        print("G0 ruler works:", r["G0"])
        for k in ("H7.1", "H7.1_on_S_res", "H7.1_on_S_actual", "H7.1_on_S_direct"):
            print(k, {a: b for a, b in r[k].items() if not a.startswith("matrix")})
        print("H7.2", {a: b for a, b in r["H7.2"].items() if a != "targets"})
        for e, t in r["H7.2"]["targets"].items():
            print("   ", e, t)
        print("H7.4", {k: v for k, v in r["H7.4"].items() if k != "computed_share"}, {k: v and round(v, 2) for k, v in r["H7.4"]["computed_share"].items()})
        print("H7.3", r["H7.3"]["SUPPORTED"], {e: (round(t["masked_jsd"], 5), t["beats"]) for e, t in r["H7.3"]["targets"].items()}, r["H7.3"]["bars"])


if __name__ == "__main__":
    main()
