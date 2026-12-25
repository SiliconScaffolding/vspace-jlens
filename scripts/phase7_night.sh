#!/usr/bin/env bash
# 🌙 The rest of the night, in order: dolphins, then the two extra checks, then the 24B, then all the verdicts.
cd /home/Ace/vspace-jlens; source hf_env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
PY=/home/codex/venv/bin/python3
bash phase7_wait_dolphins.sh || echo "$(date -Is) dolphins did not all finish, carrying on with who is ready"
while pgrep -f '^/home/codex/venv/bin/python3 fit_lens.py' >/dev/null; do sleep 20; done
bash phase7_follow.sh
m=mistral-small-24b
$PY phase7_signature.py --model $m > logs_p7_sig_$m.log 2>&1; echo "$(date -Is) SIGNATURE $m rc=$?"
if $PY -c "import json,sys;sys.exit(0 if json.load(open('results/phase7_signature_$m.json'))['a_pass'] else 1)"; then
  $PY phase7_run.py --model $m > logs_p7_run_$m.log 2>&1; echo "$(date -Is) RUN $m rc=$?"
  $PY phase7_run.py --model $m --content > logs_p7_content_$m.log 2>&1; echo "$(date -Is) CONTENT $m rc=$?"
else echo "24B: the October lens does not read this copy, so NO nudges"; fi
$PY phase7_analyze.py results/phase7_raw_*.json > PHASE7_VERDICTS.txt 2>&1; echo "$(date -Is) ANALYZE rc=$?"
echo "$(date -Is) NIGHT DONE"
