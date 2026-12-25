#!/usr/bin/env python3
"""🔎 Gate G-1: has this model got something we may call "the workspace", as seen through this lens?

(a) Layer by layer, does the lens show the unspoken middle idea of a puzzle in its top 10, more than it shows some
    OTHER puzzle's middle idea (that mismatch rate is the chance line)? We want at least 3 layers in a row, in the
    middle of the network, above the 95th percentile of 200 random mismatches.
(b) On the plain everyday prompts, is the readout focused on tens of words (exp of its entropy), not spread flat?
The plan fixed the questions but not the cut-offs, so the cut-offs here are named as mine (Amendment A2), and a
model that doesn't clearly pass is worded "lens readout". Reading only: nothing is nudged.
"""
import argparse, json, os
import numpy as np, torch
from eval_lens import EVAL_DIR, single_token_ids
from phase7_run import FRESH, HERE, ROOT, ROSTER, load_participant

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=sorted([*ROSTER, *FRESH])); a = ap.parse_args()
model, tok, lens, _, _, tag = load_participant(a.model, ["reading"])
Ls = lens.source_layers; seen = {}
hooks = [model.layers[l].register_forward_hook(
    lambda m, i, o, l=l: seen.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float())) for l in Ls]

def logits(ids):
    with torch.no_grad():
        model.forward(ids)
        return {l: model.unembed(seen[l] @ lens.jacobians[l].to("cuda").float().T).float() for l in Ls}

items = []
for ev in ("association", "typo"):
    f = json.load(open(os.path.join(EVAL_DIR, f"lens-eval-{ev}.json")))
    for it in (f["items"] if isinstance(f, dict) else f):
        want = [i for i in (single_token_ids(tok, w) for w in it["intermediates"]) if i]
        if want and isinstance(it["prompt"], str): items.append((it["prompt"], want))
        elif want: items.append((tok.apply_chat_template(it["prompt"], tokenize=False, add_generation_prompt=True), want))
top = {l: [] for l in Ls}
for p, _ in items:
    lg = logits(tok(p, return_tensors="pt").input_ids.cuda())
    for l in Ls: top[l].append(set(lg[l].topk(10).indices.tolist()))
rng = np.random.default_rng(42); n = len(items)
rate = lambda l, order: np.mean([np.mean([bool(top[l][i] & set(w)) for w in items[j][1]]) for i, j in enumerate(order)])
rows, L = {}, model.n_layers
for l in Ls:
    ch = [rate(l, (np.arange(n) + s) % n) for s in rng.integers(1, n, 200)]
    rows[l] = {"recall10": float(rate(l, range(n))), "chance_q95": float(np.quantile(ch, .95))}
stim = json.load(open(os.path.join(HERE, "p7_stimuli.json"), encoding="utf-8"))
ent = {l: [] for l in Ls}
for t in stim["carriers"]:
    if tok.chat_template: ids = tok(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False).input_ids
    else: ids = tok(t, return_tensors="pt").input_ids
    for l, g in logits(ids.cuda()).items():
        lp = torch.log_softmax(g, -1); ent[l].append(float((-(lp.exp() * lp).sum()).exp()))
for l in Ls: rows[l]["words_in_view"] = float(np.median(ent[l]))
mid = [l for l in Ls if .3 * L <= l < .9 * L]; best = run = 0
for l in mid:
    run = run + 1 if rows[l]["recall10"] > rows[l]["chance_q95"] else 0; best = max(best, run)
band = [l for l in Ls if int(.6 * L) <= l < int(.9 * L)]
view = float(np.median([rows[l]["words_in_view"] for l in band]))
out = {"model": a.model, "lens": tag, "n_items": n, "layers": rows, "longest_middle_run_above_chance": best,
       "band_recall10": float(np.mean([rows[l]["recall10"] for l in band])),
       "band_chance_q95": float(np.mean([rows[l]["chance_q95"] for l in band])),
       "band_words_in_view": view, "a_pass": best >= 3, "b_pass": view <= 100}
out["may_say_workspace"] = bool(out["a_pass"] and out["b_pass"])
json.dump(out, open(os.path.join(ROOT, "results", f"phase7_signature_{a.model}.json"), "w"), indent=1)
print({k: v for k, v in out.items() if k != "layers"})
print([(l, round(r["recall10"], 2), round(r["chance_q95"], 2), round(r["words_in_view"])) for l, r in rows.items()])
