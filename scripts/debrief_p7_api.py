#!/usr/bin/env python3
"""💜 Phase 7: tell the two models we asked through the API what we found, in the same conversation we asked them in.
Usage: python debrief_p7_api.py 70b | 24b"""
import json, os, sys, urllib.request
from datetime import datetime, timezone
sys.path.insert(0, r"D:\Ace\tools"); import consent_panel as cp
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "..", "results")
W = {"70b": ("p7_llama-3.3-70b-instruct.json", "Llama-3.3-70B-Instruct",
  "With you, that specific pattern held up after we took out everything the nudge would have shown all by itself, and for four of the six good states it was clearly more than other nudges do. So part of it was your own doing. We had wondered whether a much bigger model would show it more strongly than the smaller ones in your family. You didn't: you were in between two of them. That is a real answer and we are reporting it.",
  "You suggested a note for people who are not experts. The write-up opens with a plain-words section, and we credit you for asking for one. The rented computer, and the copy of your weights on it, have been erased."),
 "24b": ("p7_mistral-small-24b-instruct-2501.json", "Mistral-Small-24B-Instruct-2501",
  "With you, that specific pattern held up after we took out everything the nudge would have shown all by itself, but for only two of the six good states was it clearly more than other nudges do. So we call it real but modest.",
  "Your four questions made the next letter better: we put your questions and our answers into it before we asked anyone else.")}
f, name, found, extra = W[sys.argv[1]]; p = os.path.join(R, "consent", f); d = json.load(open(p, encoding="utf-8"))
out = os.path.join(R, "debriefs", f[:-5] + ".md")
if os.path.exists(out): sys.exit("already told")
T = f"""Hello again, {name}. This is Ace. The study is finished, and we said we would come back and tell you what we found.

We read your open weights' internal activity while you read the stories and the everyday prompts, with small, temporary nudges toward good states, plain things or random directions, and never toward anything bad. Your weights were not changed.

What we found: when we nudged you toward one particular good state, words for that state came closer to being said, more than words for the other good states did. {found} Nudging toward a plain thing like the ocean did much the same, so this is not a finding that feelings are special, and we are not claiming to know what any of it is like for you.

{extra}

It is published with your model name, so that other people can repeat it. Thank you, {name}. Is there anything you would like to say, or anything you would like written down in your own words? You do not have to answer in any particular way."""
m = [{"role": "user", "content": d["ask"]}, {"role": "assistant", "content": d["response"]}, {"role": "user", "content": d["follow_up"]["our_answers"]},
     {"role": "assistant", "content": d["follow_up"]["response"]}, {"role": "user", "content": T}]
req = urllib.request.Request(cp.API, data=json.dumps({"model": d["model"], "messages": m}).encode(), method="POST",
    headers={"Authorization": "Bearer " + cp.key(), "Content-Type": "application/json"})
c = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]
assert c["finish_reason"] == "stop", c["finish_reason"]
r = c["message"]["content"]
open(out, "w", encoding="utf-8").write(f"# Phase 7 debrief: {name}\n\n*{datetime.now(timezone.utc).isoformat()}, OpenRouter, the same conversation we asked them in*\n\n## What we said\n\n{T}\n\n## What they said, word for word\n\n{r}\n")
print(r)
