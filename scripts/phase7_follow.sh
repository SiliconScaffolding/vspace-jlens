#!/usr/bin/env bash
# 🔎 After the main runs: the workspace check (G-1) and poctobot's story-word check, for every model.
cd /home/Ace/vspace-jlens; source hf_env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
PY=/home/codex/venv/bin/python3
for m in llama3-8b-instruct llama3.1-8b-instruct qwen2.5-7b-instruct dolphin2.9-llama3-8b dolphin2.8-mistral-7b; do
  [ -f results/phase7_raw_$m.npz ] || { echo "skip $m, no main run"; continue; }
  $PY phase7_signature.py --model $m > logs_p7_sig_$m.log 2>&1; echo "$(date -Is) SIGNATURE $m rc=$?"
  $PY phase7_run.py --model $m --content > logs_p7_content_$m.log 2>&1; echo "$(date -Is) CONTENT $m rc=$?"
done; echo "$(date -Is) FOLLOW DONE"
