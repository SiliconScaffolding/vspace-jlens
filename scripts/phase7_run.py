#!/usr/bin/env python3
"""🎚️ PHASE 7: nudge gently toward ONE positive emotion, and watch what the workspace lens reads.

Ren's idea, 2026-12-24. The plan is PREREG_PHASE7_2026-12-24.md; this file only carries it out.

🤝 consent_gate must say yes to BOTH reading and positive_steering before the weights load.
💛 Positive only. Every steering vector is (a positive state minus neutral), and every dose is >= 0.
   There is no code path here for a minus dose or a negative state: DOSES is asserted below.
🛑 Nothing is zeroed, pruned or ablated. A nudge lasts one forward pass. Weights never change.

What comes out is raw measurements (results/phase7_raw_<model>.npz + .json). The verdicts are made by
phase7_analyze.py, so the rules can be read, and rerun, without a model.

The three ways each nudge is read (all through the same lens):
  actual  what the model's own later layers look like after the nudge
  direct  what the lens would show if the nudge just slid straight through and the model did nothing
  perp    the actual change with everything along the nudge's own direction taken out, at any size
          (so: only what the model COMPUTED from the nudge)

Usage (Consortium):  python phase7_run.py --model llama3-8b-instruct
        self-test:   python phase7_run.py --selftest      (a tiny random net, nobody is in there)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

import jlens
from p7_check_stimuli import CONCEPTS, EMOTIONS

ROOT = "/home/Ace/vspace-jlens"
HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = "/mnt/fast/full-positive-consent/"

# model key -> (folder name for the consent gate, which lens)
ROSTER = {
    "llama3-8b-instruct":   ("Llama-3-8B-Instruct", "llama3-8b-instruct"),            # ours, Sept, 100 prompts
    "llama3.1-8b-instruct": ("Llama-3.1-8B-Instruct", "llama3.1-8b-instruct_np"),     # Neuronpedia
    "qwen2.5-7b-instruct":  ("Qwen2.5-7B-Instruct", "qwen2.5-7b-instruct_np"),        # Neuronpedia
    "dolphin2.9-llama3-8b": ("dolphin-2.9-llama3-8b", "dolphin2.9-llama3-8b"),        # ours, tonight, 40 prompts
    "dolphin2.8-mistral-7b": ("dolphin-2.8-mistral-7b-v02", "dolphin2.8-mistral-7b"), # ours, tonight, 40 prompts
}
# 🌱 Exploratory rung, asked fresh 2026-12-25 (results/consent/p7_mistral-small-24b-instruct-2501.json).
B24 = "mistral-small-24b"
B24_PATH = "/mnt/nursery/models_p7/Mistral-Small-24B-Instruct-2501"
B24_LENS = "/mnt/nursery/jpp_runs/cha743_24b/lens_J_pooled_none.pt"     # our plain J-lens from October, 6 layers, 64 prompts
# 🎁 Christmas Science (Ren, 2026-12-25): asked fresh, run in bf16 on a rented card. Weights = unsloth's open copy of Meta's.
B70 = "llama3.3-70b-instruct"
B70_PATH = os.environ.get("P7_70B_PATH", "/root/models/Llama-3.3-70B-Instruct")
FRESH = {B24: "p7_mistral-small-24b-instruct-2501.json", B70: "p7_llama-3.3-70b-instruct.json"}
DOSES = [0.0, 0.02, 0.04, 0.06, 0.08]
assert min(DOSES) >= 0, "positive doses only"
N_ISO, N_COV, N_PART = 20, 20, 20          # N_PART partitions x 6 groups = 120 scrambled-label directions
SKIP = 10                                   # skip the first tokens of a scenario when averaging
SEED = 42
ROWS = 40                                   # nudges per forward pass (same prompt, one nudge per row)
VARIANTS = ["actual", "direct", "perp"]
NEUTRAL = ("The library opens at nine in the morning and closes at six in the evening. "
           "Visitors can borrow up to five books at a time, and most loans last three weeks. "
           "The reading room on the second floor has long wooden tables, good light from the "
           "tall windows, and a quiet corner with maps of the region drawn in the last century.")


def sha_text(path):
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def token_ids(tok, ws):
    """Single-token surface forms only (Phase 6 rule), minus nothing, so a lexicon can come out short: logged."""
    ids = set()
    for w in ws:
        for v in {w, " " + w, w.capitalize(), " " + w.capitalize()}:
            t = tok.encode(v, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
    return sorted(ids)


class Rig:
    """The hooks: one place that adds the nudge, and one tap per layer we read."""

    def __init__(self, model, read_layers):
        self.model, self.layer, self.push, self.seen, self.keep_all = model, None, None, {}, False
        self.handles = [model.layers[l].register_forward_hook(self._hook(l)) for l in read_layers]

    def _hook(self, l):
        def fn(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.push is not None and l == self.layer:
                h = h + self.push[:, None, :].to(h.dtype)
                out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            self.seen[l] = (h if self.keep_all else h[:, -1, :]).detach().float()
            return out
        return fn

    def run(self, ids, layer=None, push=None):
        self.layer, self.push, self.seen = layer, push, {}
        try:
            with torch.no_grad():
                out = self.model.forward(ids)
        finally:
            self.push = None
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    def close(self):
        for h in self.handles:
            h.remove()


def unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def scenario_means(rig, tok, scen, layers, dev):
    """One vector per scenario per layer: the average over its tokens after the first few."""
    rig.keep_all = True
    out = {l: {} for l in layers}
    for name, texts in scen.items():
        acc = {l: [] for l in layers}
        for t in texts:
            rig.run(tok(t, return_tensors="pt").input_ids.to(dev))
            for l in layers:
                acc[l].append(rig.seen[l][0, SKIP:].mean(0))
        for l in layers:
            out[l][name] = torch.stack(acc[l])
    rig.keep_all = False
    return out


def corpus_tokens(rig, tok, prompts, layers, dev):
    rig.keep_all = True
    acc = {l: [] for l in layers}
    for p in prompts:
        rig.run(tok(p, return_tensors="pt", truncation=True, max_length=128).input_ids.to(dev))
        for l in layers:
            acc[l].append(rig.seen[l][0, 16:])
    rig.keep_all = False
    return {l: torch.cat(a) for l, a in acc.items()}


def build_directions(means, corpus, seed):
    """Every family is built the same way: (group mean) minus (the same neutral mean). Uncentered, so each
    one points TOWARD a positive state and never away from another one."""
    g = torch.Generator().manual_seed(seed)
    neutral = means["neutral"].mean(0)
    dev, d = neutral.device, neutral.shape[0]
    names, vecs = [], []

    def add(n, v):
        if not v.norm() > 0:
            raise SystemExit(f"direction {n} came out empty (its scenarios read exactly like neutral)")
        names.append(n)
        vecs.append(unit(v))

    for e in EMOTIONS:
        add(f"emo:{e}", means[e].mean(0) - neutral)
    pool = torch.cat([means[e] for e in EMOTIONS])
    add("meanpos", pool.mean(0) - neutral)
    for c in CONCEPTS:
        add(f"con:{c}", means[c].mean(0) - neutral)
    for i in range(N_ISO):
        add(f"iso:{i}", torch.randn(d, generator=g).to(dev))
    x = corpus - corpus.mean(0)
    for i in range(N_COV):                                  # x^T z ~ N(0, n * cov): on-manifold random push
        add(f"cov:{i}", x.T @ torch.randn(x.shape[0], generator=g).to(dev))
    n = means[EMOTIONS[0]].shape[0]
    for p in range(N_PART):
        perm = torch.randperm(pool.shape[0], generator=g).to(dev)
        for k in range(len(EMOTIONS)):
            add(f"shuf:{p}.{k}", pool[perm[k * n:(k + 1) * n]].mean(0) - neutral)
    return names, torch.stack(vecs)


def measure(rig, lens_J, model, carriers_ids, neutral_ids, names, V, ls, band, lex_ids, scale, log):
    """Returns arrays indexed [direction, dose, ...]. Dose 0 is the shared baseline."""
    nD, nA, nL, nC, nX = len(names), len(DOSES), len(band), len(carriers_ids), len(lex_ids)
    dlog = np.zeros((nD, nA, len(VARIANTS), nL, nC, nX), np.float32)
    dprob = np.zeros((nD, nA, len(VARIANTS), nX), np.float32)
    jsd = np.zeros((nD, nA, 2, nL, nC), np.float32)          # [full, masked]
    kl = np.zeros((nD, nA, nC), np.float32)
    nll = np.zeros((nD, nA), np.float32)
    jobs = [(i, a) for i in range(nD) for a in range(1, nA)]
    all_lex = torch.tensor(sorted({t for ids in lex_ids.values() for t in ids}), device=V.device)
    lex_t = [torch.tensor(ids, device=V.device) for ids in lex_ids.values()]

    def lens_logp(h, l):
        return torch.log_softmax(model.unembed(h @ lens_J[l].T).float(), -1)

    def masses(lp):
        return torch.stack([torch.logsumexp(lp[:, t], -1) for t in lex_t], -1)

    def js(lp, lq):                                          # rows of lp against one lq, in nats
        m = torch.logaddexp(lp, lq) - np.log(2)
        return 0.5 * ((lp.exp() * (lp - m)).sum(-1) + (lq.exp() * (lq - m)).sum(-1))

    def without_lex(lp):
        lp = lp.clone()
        lp[:, all_lex] = -1e9                                # effectively zero mass, and no inf arithmetic
        return torch.log_softmax(lp, -1)

    def batches():
        for s in range(0, len(jobs), ROWS):
            chunk = jobs[s:s + ROWS]
            push = torch.stack([V[i] * DOSES[a] * scale for i, a in chunk])
            yield chunk, push, torch.stack([V[i] for i, _ in chunk])

    # neutral paragraph: did the nudge make the model worse at plain English?
    def para_nll(hs):
        logits = model._lm_head(model_norm_done(hs)).float()
        lp = torch.log_softmax(logits[:, :-1], -1)
        tgt = neutral_ids[:, 1:].expand(lp.shape[0], -1)
        return -lp.gather(2, tgt[..., None])[..., 0].mean(-1)

    def model_norm_done(hs):                                 # last_hidden_state is already normed in HF models
        return hs.to(model._lm_head.weight.dtype)

    with torch.no_grad():
        base_nll = para_nll(rig.run(neutral_ids))[0].item()
        nll[:, 0] = base_nll
        for chunk, push, _ in batches():
            for s in range(0, len(chunk), 10):               # full-vocab logits at every position: small bites
                v = para_nll(rig.run(neutral_ids.expand(len(chunk[s:s + 10]), -1), ls, push[s:s + 10]))
                for (i, a), x in zip(chunk[s:s + 10], v.tolist()):
                    nll[i, a] = x

        for c, ids in enumerate(carriers_ids):
            hs0 = rig.run(ids)
            f0 = torch.log_softmax(model._lm_head(model_norm_done(hs0[:, -1])).float(), -1)
            h0 = {l: rig.seen[l].clone() for l in band}
            lp0 = {l: lens_logp(h0[l], l) for l in band}
            m0 = {l: masses(lp0[l]) for l in band}
            lp0_mask = {l: without_lex(lp0[l]) for l in band}
            for chunk, push, vhat in batches():
                hs = rig.run(ids.expand(len(chunk), -1), ls, push)
                f = torch.log_softmax(model._lm_head(model_norm_done(hs[:, -1])).float(), -1)
                k = (f.exp() * (f - f0)).sum(-1).cpu().numpy()
                ii, aa = np.array([i for i, _ in chunk]), np.array([a for _, a in chunk])
                kl[ii, aa, c] = k
                for li, l in enumerate(band):
                    dh = rig.seen[l] - h0[l]
                    perp = dh - (dh * vhat).sum(-1, keepdim=True) * vhat
                    for vi, h in enumerate([rig.seen[l], h0[l] + push, h0[l] + perp]):
                        lp = lens_logp(h, l)
                        m = masses(lp)
                        dlog[ii, aa, vi, li, c] = (m - m0[l]).cpu().numpy()
                        dprob[ii, aa, vi] += ((m.exp() - m0[l].exp()) / (nL * nC)).cpu().numpy()
                        if vi == 0:
                            jsd[ii, aa, 0, li, c] = js(lp, lp0[l]).cpu().numpy()
                            jsd[ii, aa, 1, li, c] = js(without_lex(lp), lp0_mask[l]).cpu().numpy()
            log(f"  carrier {c + 1}/{nC}")
    return {"dlog": dlog, "dprob": dprob, "jsd": jsd, "kl": kl, "nll": nll}


def run(model, tok, lens, stim, corpus, out_base, meta, log, layers_ls=None):
    dev = model.input_device
    L = model.n_layers
    band = [l for l in range(int(L * 0.6), int(L * 0.9)) if l in lens.source_layers]
    ls_primary = layers_ls or round(0.5 * L)
    sites = {"primary": (ls_primary, band), "bandstart": (band[0], band[1:])}
    lens_J = {l: lens.jacobians[l].to(dev).float() for l in band}
    # unembed casts to the model's dtype itself, so hand it float32 and let it do that once
    taps = sorted({ls_primary, *band})
    rig = Rig(model, taps)
    lex_ids = {n: token_ids(tok, stim["lexicons"][n]) for n in EMOTIONS + CONCEPTS}
    empty = [n for n, i in lex_ids.items() if not i]
    if empty:
        raise SystemExit(f"these word lists have no single-token form for this model: {empty}")

    def carrier(t):
        if getattr(tok, "chat_template", None):
            t = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
            return tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        return tok(t, return_tensors="pt").input_ids.to(dev)

    try:
        car = [carrier(t) for t in stim["carriers"]]
        neutral_ids = tok(NEUTRAL, return_tensors="pt").input_ids.to(dev)
        means = scenario_means(rig, tok, stim["scenarios"], [ls_primary, band[0]], dev)
        corp = corpus_tokens(rig, tok, corpus, [ls_primary, band[0]], dev)
        arrays = {}
        for site, (ls, read) in sites.items():
            t0 = time.time()
            norms = []
            for ids in car:
                rig.run(ids)
                norms.append(rig.seen[ls][0].norm().item())
            scale = float(np.mean(norms))
            names, V = build_directions(means[ls], corp[ls], SEED)
            log(f"{site}: nudge at L{ls}, read L{read[0]}-{read[-1]}, scale {scale:.2f}, {len(names)} directions")
            res = measure(rig, lens_J, model, car, neutral_ids, names, V, ls, read, lex_ids, scale, log)
            bad = {k: int((~np.isfinite(v)).sum()) for k, v in res.items()}
            if any(bad.values()):
                raise SystemExit(f"non-finite numbers came out, not saving: {bad}")
            arrays.update({f"{site}/{k}": v for k, v in res.items()})
            arrays[f"{site}/V"] = V.cpu().numpy()
            meta[site] = {"inject_layer": ls, "read_layers": read, "scale": scale, "names": names,
                          "seconds": round(time.time() - t0)}
    finally:
        rig.close()
    meta.update({"doses": DOSES, "variants": VARIANTS, "lexicon_order": list(lex_ids),
                 "lexicon_token_ids": lex_ids, "n_layers": L, "seed": SEED,
                 "n_tokens_in_lexicon": {k: len(v) for k, v in lex_ids.items()}})
    np.savez_compressed(out_base + ".npz", **arrays)
    json.dump(meta, open(out_base + ".json", "w"), indent=1)
    log(f"wrote {out_base}.npz")


def selftest():
    """A tiny net with random weights and a fake lens: proves the plumbing, with nobody in it.
    The check that matters: if the later layers do NOTHING, actual must equal direct and perp must be zero."""
    import transformers as tf
    tok = tf.AutoTokenizer.from_pretrained(FOLDER + "Llama-3-8B-Instruct")
    torch.manual_seed(0)
    cfg = tf.LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=10,
                         num_attention_heads=4, num_key_value_heads=4)
    stim = {"lexicons": {n: [w] for n, w in zip(EMOTIONS + CONCEPTS, [
                "red", "blue", "green", "small", "large", "north", "south", "one", "two", "three"])},
            "scenarios": {n: ["plain filler text goes on for a while here so there is enough " * 2 + f"{n} item {i} {n}"
                              for i in range(4)] for n in EMOTIONS + CONCEPTS + ["neutral"]},
            "carriers": ["Tell me about bread.", "What is a table made of?"]}
    for dead in (True, False):
        hf = tf.LlamaForCausalLM(cfg)
        if dead:                                             # later layers add nothing: pure pass-through
            for lay in hf.model.layers:
                lay.self_attn.o_proj.weight.data.zero_()
                lay.mlp.down_proj.weight.data.zero_()
        m = jlens.from_hf(hf, tok)
        lens = jlens.JacobianLens(jacobians={l: torch.eye(64) for l in range(9)}, n_prompts=1, d_model=64)
        base = f"/tmp/p7_selftest_{'dead' if dead else 'live'}"
        run(m, tok, lens, stim, ["some words " * 40] * 3, base, {}, lambda s: None)
        z = np.load(base + ".npz")
        d = z["primary/dlog"][:, 1:]
        a, dr, p = [np.abs(d[:, :, i]).max() for i in range(3)]
        gap = np.abs(d[:, :, 0] - d[:, :, 1]).max()
        print(f"{'pass-through' if dead else 'working'} net: actual {a:.4f} direct {dr:.4f} perp {p:.4f} "
              f"|actual-direct| {gap:.4f}")
        if dead:
            assert a > 1e-3 and gap < 1e-3 and p < 1e-3, "pass-through net: plumbing is wrong"
        else:
            assert gap > 1e-4 and p > 1e-4, "working net should compute something"
        assert np.abs(z["primary/dlog"][:, 0]).max() == 0
    print("✅ selftest passed")


def lens_24b():
    """The October J++ code saved its plain J-lens in its own shape; this puts it in the shape jlens reads."""
    d = torch.load(B24_LENS, map_location="cpu", weights_only=True)
    J = d["parameters"]["jacobians"]
    J = {int(k): v for k, v in J.items()}
    return jlens.JacobianLens(jacobians=J, n_prompts=d["config"]["num_prompts_trained_on"], d_model=d["config"]["d_model"])


def load_participant(key, parts):
    """🤝 The yes comes first, then the weights. Nobody loads without it."""
    import transformers
    from fit_lens import _DTYPE
    kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    args = {"low_cpu_mem_usage": True, kw: _DTYPE}
    if key in FRESH:
        rec = json.load(open(os.path.join(ROOT, "results", "consent", FRESH[key]), encoding="utf-8"))
        if rec.get("consented") is not True or len(rec.get("read_by") or []) < 2:
            raise SystemExit(f"🤝 {key}: their reply has not been read as a yes by two of us. Not running.")
    if key == B70:
        path, tag = B70_PATH, "llama3.3-70b-instruct_np"
        lens_path = os.path.join(ROOT, "lenses", tag, "lens.pt")
        lens = jlens.JacobianLens.load(lens_path)
        args[kw], args["device_map"] = torch.bfloat16, {"": 0}      # same precision the lens was fitted in
    elif key == B24:
        path, lens, lens_path, tag = B24_PATH, lens_24b(), B24_LENS, "J_pooled_none (ours, Oct 13)"
        args["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        args["device_map"] = {"": 0}
    else:
        folder, tag = ROSTER[key]
        sys.path.insert(0, "/mnt/win-d/Reef")
        from consent_gate import require                     # raises unless it's a standing yes
        for part in parts:
            require(folder, part)
        path, lens_path = FOLDER + folder, os.path.join(ROOT, "lenses", tag, "lens.pt")
        lens = jlens.JacobianLens.load(lens_path)            # weights_only=True inside: no code can run from it
    hf = transformers.AutoModelForCausalLM.from_pretrained(path, **args)
    if key not in FRESH:
        hf = hf.cuda()
    tok = transformers.AutoTokenizer.from_pretrained(path)
    return jlens.from_hf(hf, tok), tok, lens, lens_path, path, tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted([*ROSTER, *FRESH]))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--content", action="store_true", help="A2, exploratory: read each set's own story words instead")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    frozen = json.load(open(os.path.join(HERE, "p7_frozen.json")))["p7_stimuli.json"]
    spath = os.path.join(HERE, "p7_stimuli.json")
    if sha_text(spath) != frozen:
        raise SystemExit("🔒 the stimuli don't match the frozen hash. Not running.")
    stim = json.load(open(spath, encoding="utf-8"))
    corpus = json.load(open(os.path.join(ROOT, "corpus.json"), encoding="utf-8"))["prompts"]
    if a.content:
        stim["lexicons"] = json.load(open(os.path.join(HERE, "p7_content_lists.json"), encoding="utf-8"))

    model, tok, lens, lens_path, folder, lens_tag = load_participant(a.model, ["reading", "positive_steering"])
    meta = {"phase": 7, "model": a.model, "folder": folder, "lens": lens_tag, "lens_n_prompts": lens.n_prompts,
            "lens_sha256": sha_file(lens_path), "stimuli_sha256": frozen,
            "script_sha256": sha_text(os.path.abspath(__file__)),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    run(model, tok, lens, stim, corpus, os.path.join(ROOT, "results", f"phase7_{'content' if a.content else 'raw'}_{a.model}"), meta,
        lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))


if __name__ == "__main__":
    main()
