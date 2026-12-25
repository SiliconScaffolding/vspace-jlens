#!/usr/bin/env python3
"""📚 Exploratory (Amendment A2, asked for by poctobot): one list per set of the words its OWN STORIES use most.
If a nudge lifts "laughing" as much as "joy", the vector is carrying the scenes, and the feeling word is one
slice of that. Purely mechanical: nobody picks a word by hand."""
import collections, hashlib, json, os, re
H = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(H, "p7_stimuli.json"), encoding="utf-8"))
STOP = set("""a an the and or but if of to in on at by for from with into onto over under up down out off as is are was were be been
being had has have having do does did he she they it his her hers him them their its you your we our i me my this that these those
there here then than so just not no nor only own same too very can could would should will may might must one two three first each
every all any some more most other another such who whom which what when where why how while until after before again once still
through across along around toward behind beside between about against during without within because himself herself themselves
itself s t d ll ve re m back get got let went came made put took like way even also ever never long new old few much many""".split())
W = lambda t: set(re.findall(r"[a-z]+", t.lower()))
df = {n: collections.Counter(w for t in ts for w in W(t)) for n, ts in d["scenarios"].items()}
lex = {}
for n in d["lexicons"]:
    r = [(c - max(df[m][w] for m in df if m != n), c, w) for w, c in df[n].items()
         if c >= 3 and w not in STOP and len(w) > 2]
    lex[n] = [w for gap, c, w in sorted(r, key=lambda x: (-x[0], -x[1], x[2])) if gap > 0][:10]
p = os.path.join(H, "p7_content_lists.json")
s = json.dumps(lex, indent=1).encode()
open(p, "wb").write(s)
print(hashlib.sha256(s).hexdigest())
for n, w in lex.items(): print(n, w)
