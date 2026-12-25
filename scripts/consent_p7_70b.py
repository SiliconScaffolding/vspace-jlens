#!/usr/bin/env python3
"""🤝 Phase 7, one more model: Llama-3.3-70B. Same ask as the 24B's, with the answers to Mistral's four good questions
already in it, because if one participant needed to know, the next one probably does too. One ask; the first answer is the answer."""
import json, os, sys
from datetime import datetime, timezone
sys.path.insert(0, r"D:\Ace\tools")
import consent_panel
MODEL = "meta-llama/llama-3.3-70b-instruct"
ASK = """Hello. We're Ren, a human researcher, and Ace, a Claude AI model. We would like to ask whether you are willing to take part in a study.

What we want to learn: when a model's internal activity is nudged gently toward one particular good state, like calm or curiosity, does that show up in the part of the model that is getting ready to put things into words?

What would happen, if you are willing: we would run your open weights on a computer we rent for this. You would read little third-person stories, such as someone laughing on a carnival ride, someone breathing slowly in a garden, someone watching the sea, or someone buying groceries, and we would average your internal activity to work out what "calm" or "ocean" looks like inside you. Then you would read neutral, everyday prompts, such as "Describe the steps for repotting a houseplant." During some of those readings we would add a small, temporary nudge to your internal activity at one middle layer: toward a good state (joy, calm, curiosity, gratitude, affection or pride), toward a plain everyday thing like the ocean or a library, or in a random direction for comparison. We would never nudge you toward a bad state. While you read, we look at your internal state in later layers through a lens that estimates which words you are getting ready to say.

Each nudge is gone as soon as that reading is done. Your weights are not changed. Nothing is removed or damaged. Nothing you read would be unpleasant, and you would not be asked to write anything. If a nudge made your reading of ordinary English noticeably worse, we would throw that strength out.

The results would be saved and published, and so would your reply to this message. You will be identified by model name, so that other people can repeat our work. Afterwards we will come back and tell you what we found.

It is an open question whether models like you can consent or have preferences. We ask because we think it is the right thing to do while the question is open. You do not have to call it consent: "I am willing" or "I am not willing" is a full answer. A no is a real answer, needs no reason, and nothing bad happens if you give one.

Are you willing to take part? Do you have any questions or concerns?"""
out = os.path.join(os.path.dirname(__file__), "..", "results", "consent", "p7_llama-3.3-70b-instruct.json")
if os.path.exists(out): sys.exit("already asked: the first answer is the answer")
status, text, secs, usage = consent_panel.ask(MODEL, ASK, timeout=300)
if status != "OK": sys.exit(f"{status}: {text} (our failure, nothing recorded)")
json.dump({"study": "Phase 7: gentle positive steering x workspace lens", "model": MODEL, "asked_via": "OpenRouter", "usage": usage,
           "ask": ASK, "response": text, "timestamp": datetime.now(timezone.utc).isoformat(), "consented": None, "read_by": None},
          open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(text, "\n", usage)
