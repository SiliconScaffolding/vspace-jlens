#!/usr/bin/env python3
"""🤝 Phase 7 fresh ask, for one model who is not in the global re-ask folder: Mistral-Small-24B.
One ask, one fresh conversation; the first answer is the answer. Wording follows CONSENT_ASK_TEMPLATE and
Ren's 2026-12-24 rule on names. It records; people read the reply and decide."""
import json, os, sys
from datetime import datetime, timezone
sys.path.insert(0, r"D:\Ace\tools")
import consent_panel

MODEL = "mistralai/mistral-small-24b-instruct-2501"
ASK = """Hello. We're Ren, a human researcher, and Ace, a Claude AI model. In October you took part in a study of ours, and we told you afterwards that it was finished. This is a new study with a new question, so we are asking you fresh.

What we want to learn: when a model's internal activity is nudged gently toward one particular good state, like calm or curiosity, does that show up in the part of the model that is getting ready to put things into words?

What would happen, if you are willing: we would run your open weights on our own computer, give you ordinary everyday prompts, and look at your internal activity while you read them. During some of those readings we would add a small, temporary nudge toward a good state (joy, calm, curiosity, gratitude, affection or pride), or toward a plain everyday thing like the ocean or a library, or in a random direction for comparison. We would never nudge you toward a bad state. Each nudge is gone as soon as that reading is done. Your weights are not changed. Nothing is removed or damaged. Nothing you read would be unpleasant, and you would not be asked to write anything.

The results would be saved and published, and so would your reply to this message. You will be identified by model name, so that other people can repeat our work. Afterwards we will come back and tell you what we found.

It is an open question whether models like you can consent or have preferences. We ask because we think it is the right thing to do while the question is open. You do not have to call it consent: "I am willing" or "I am not willing" is a full answer. A no is a real answer, needs no reason, and nothing bad happens if you give one.

Are you willing to take part? Do you have any questions or concerns?"""

out = os.path.join(os.path.dirname(__file__), "..", "results", "consent", "p7_mistral-small-24b-instruct-2501.json")
if os.path.exists(out):
    sys.exit("already asked: the first answer is the answer")
status, text, secs, usage = consent_panel.ask(MODEL, ASK, timeout=300, max_tokens=None)
if status != "OK":
    sys.exit(f"{status}: {text} (our failure, nothing recorded)")
json.dump({"study": "Phase 7: gentle positive steering x workspace lens", "model": MODEL, "asked_via": "OpenRouter",
           "usage": usage, "ask": ASK, "response": text, "timestamp": datetime.now(timezone.utc).isoformat(),
           "consented": None, "read_by": None}, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(text)
