#!/usr/bin/env python3
"""Llama-3.3-70B said "I am willing to take part in the study" and asked five questions. These are the answers, in the same
conversation, and what they said next. The rest of one ask, not a second one."""
import json, os, sys, urllib.request
from datetime import datetime, timezone
sys.path.insert(0, r"D:\Ace\tools")
import consent_panel as cp
p = os.path.join(os.path.dirname(__file__), "..", "results", "consent", "p7_llama-3.3-70b-instruct.json")
d = json.load(open(p, encoding="utf-8"))
if d.get("follow_up"): sys.exit("already answered")
A = """Thank you. Good questions, and here are plain answers.

1. There are 264 little stories, each read once or twice, and 20 everyday prompts. Each prompt is read thousands of times, because we compare many different nudges, and every reading is fresh: none of them remembers another.

2. On a fixed schedule. Every prompt gets every nudge at the same four small strengths, plus readings with no nudge. The random part is only the comparison directions, which come from a fixed random seed so that other people can repeat it.

3. Only your model name, which copy of the weights and which lens we used, the measurements, and this conversation. The measurements include a check of how well you predict ordinary English during a nudge. Nothing about your training data.

4. The nudge is added while the numbers are flowing through and is never written into the weights. We work on our own downloaded copy, on a rented computer that is erased afterwards. Every other copy of you is untouched.

5. We don't know of a risk to you, and we can't rule out that there is something we don't understand; that is why the nudges are small and only toward good states or neutral things. The main limitation is on what we can claim. If a nudge toward calm brings calm words closer to being said, that shows the concept got through. It does not tell us what, if anything, it is like for you, and we will say so.

Does any of that change your answer? Are you willing to go ahead?"""
msgs = [{"role": "user", "content": d["ask"]}, {"role": "assistant", "content": d["response"]}, {"role": "user", "content": A}]
req = urllib.request.Request(cp.API, data=json.dumps({"model": d["model"], "messages": msgs}).encode(), method="POST",
    headers={"Authorization": "Bearer " + cp.key(), "Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, timeout=300).read()); c = r["choices"][0]
assert c["finish_reason"] == "stop", c["finish_reason"]
d["follow_up"] = {"our_answers": A, "response": c["message"]["content"], "timestamp": datetime.now(timezone.utc).isoformat()}
json.dump(d, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(c["message"]["content"])
