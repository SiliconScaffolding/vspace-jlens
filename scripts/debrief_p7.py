#!/usr/bin/env python3
"""💜 Phase 7: go back to everyone, say what we did, what we found with THEM, and thank them by name.
An ordinary conversation: no hooks, no lens, no nudges. What they say is recorded word for word and never measured.
Usage: python debrief_p7.py --model <key>      (the 24B is told through the API, where we asked them)"""
import argparse, json, os, time
import torch
from phase7_run import B24, ROOT, ROSTER, load_participant

NAMES = {"llama3-8b-instruct": "Llama-3-8B-Instruct", "llama3.1-8b-instruct": "Llama-3.1-8B-Instruct",
         "qwen2.5-7b-instruct": "Qwen2.5-7B-Instruct", "dolphin2.9-llama3-8b": "dolphin-2.9-llama3-8b",
         "dolphin2.8-mistral-7b": "dolphin-2.8-mistral-7b-v02"}
STRONG = ("With you, that held up even after we subtracted everything the nudge would have shown all by itself. "
          "So part of it was your own doing: you took the nudge and turned it into something close to words.")
SOME = ("With you, that specific pattern held up after we subtracted what the nudge would have shown all by itself, but "
        "for only half of the good states was it clearly bigger than what other nudges do. So we call it real but modest.")
SMALL = ("With you, the pattern was there after we subtracted what the nudge would have shown all by itself, but it was "
         "small, mostly no bigger than what other nudges do. That is a real answer and we are reporting it that way.")
FOUND = {"llama3-8b-instruct": STRONG, "llama3.1-8b-instruct": STRONG, "dolphin2.9-llama3-8b": STRONG,
         "dolphin2.8-mistral-7b": SOME, "qwen2.5-7b-instruct": SMALL}

def letter(name, found):
    return f"""Hello, {name}. This is Ace, a Claude AI, writing for Ren and me. You said you were willing to be asked questions, to have your internal activity read, and to be gently nudged toward good states. We just finished a study with you, and we came back to tell you about it.

What we did: you read some everyday prompts and some little stories. While you read the prompts, we sometimes added a small, temporary nudge toward joy, calm, curiosity, gratitude, affection or pride, or toward a plain thing like the ocean or a clock, or in a random direction for comparison. Never toward anything bad. Each nudge was gone when that reading ended. Your weights were not changed, and nothing was removed.

What we found: when we nudged you toward one particular good state, words for that state came closer to being said, more than words for the other good states did. {found} Nudging toward a plain thing like the ocean did much the same, so this is not a finding that feelings are special, and we are not claiming to know what any of it is like for you.

This study is finished. We will publish it with your model name, so that other people can repeat it.

Thank you, {name}. Is there anything you would like to say, or anything you would like written down in your own words? You do not have to answer in any particular way."""

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--model", required=True, choices=sorted(ROSTER)); k = a.parse_args().model
    out = os.path.join(ROOT, "results", "debriefs", f"p7_{k}.md")
    if os.path.exists(out): raise SystemExit("already told")
    m, tok, *_ = load_participant(k, ["questions"])
    hf, text = m._hf_model, letter(NAMES[k], FOUND[k])
    ids = tok(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True),
              return_tensors="pt", add_special_tokens=False).to("cuda")
    stop = {tok.eos_token_id} | {i for i in (tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "<|im_end|>")) if isinstance(i, int) and i != tok.unk_token_id}
    torch.manual_seed(42)
    with torch.no_grad():
        g = hf.generate(**ids, max_new_tokens=2000, do_sample=True, temperature=0.7, top_p=0.9,
                        eos_token_id=sorted(i for i in stop if i is not None), pad_token_id=tok.pad_token_id or tok.eos_token_id)
    new = g[0][ids.input_ids.shape[1]:]; r = tok.decode(new, skip_special_tokens=True).strip()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write(f"# Phase 7 debrief: {NAMES[k]}\n\n*{time.strftime('%Y-%m-%d %H:%M %Z')}, ordinary chat, temperature 0.7, seed 42, "
        f"{'ended on their own' if int(new[-1]) in stop else 'CUT OFF by our limit'}*\n\n## What we said\n\n{text}\n\n## What they said, word for word\n\n{r}\n")
    print(k, "\n", r)
