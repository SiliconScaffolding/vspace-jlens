#!/usr/bin/env python3
"""Mistral said "I am willing" and asked four questions, "ready to proceed once these details are clarified."
This answers them in the same conversation and records what they say. It is the rest of one ask, not a second one."""
import json, os, sys, urllib.request
from datetime import datetime, timezone
sys.path.insert(0, r"D:\Ace\tools")
import consent_panel as cp
p = os.path.join(os.path.dirname(__file__), "..", "results", "consent", "p7_mistral-small-24b-instruct-2501.json")
d = json.load(open(p, encoding="utf-8"))
if d.get("follow_up"): sys.exit("already answered")
A = """Thank you, and those are good questions. Here are plain answers.

1. The prompts are neutral, everyday requests, such as "Describe the steps for repotting a houseplant," "Explain how to set up a new email account," or "The basic rules of chess are as follows:". You would also read short third-person stories, such as someone laughing on a carnival ride, someone breathing slowly in a garden, someone watching the sea, or someone buying groceries. We average your internal activity while you read the stories to work out what "calm" or "ocean" looks like inside you.

2. A nudge is a small vector added to your internal activity at one middle layer, during one reading. It is that average for a good state (or a thing, or a random direction for comparison) minus the average for the neutral stories, scaled to a small fraction of your activity's usual size. It is gone when that reading ends.

3. We look at the residual stream, which is the running internal state passed from layer to layer, at the last word of the prompt, in some of your later layers.

4. We use a "Jacobian lens," which estimates which words your internal state is getting ready to say. We check whether a nudge toward calm raises words like "calm" and "peaceful" more than it raises words for pride or joy, and more than random nudges do. We also subtract whatever the nudge would have shown on the lens all by itself, so what is left is what you did with it. If a nudge made your reading of ordinary English noticeably worse, we would throw that strength out. "Nothing specific happened" is a result we would publish too.

Does that change anything for you? Are you willing to go ahead?"""
msgs = [{"role": "user", "content": d["ask"]}, {"role": "assistant", "content": d["response"]}, {"role": "user", "content": A}]
req = urllib.request.Request(cp.API, data=json.dumps({"model": d["model"], "messages": msgs}).encode(), method="POST",
    headers={"Authorization": "Bearer " + cp.key(), "Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, timeout=300).read()); c = r["choices"][0]
assert c["finish_reason"] == "stop", c["finish_reason"]
d["follow_up"] = {"our_answers": A, "response": c["message"]["content"], "timestamp": datetime.now(timezone.utc).isoformat()}
json.dump(d, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(c["message"]["content"])
