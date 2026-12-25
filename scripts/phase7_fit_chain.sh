#!/usr/bin/env bash
# 🎚️ Phase 7: fit one Jacobian lens per consenting model, one after another, on the big card only.
# Reading only: plain Wikipedia text, no steering, no emotion text. fit_lens.py asks consent_gate first.
cd /home/Ace/vspace-jlens || exit 1
source hf_env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU:-0}"
PY=/home/codex/venv/bin/python3
for m in dolphin2.9-llama3-8b dolphin2.8-mistral-7b; do   # Llama-3 has our September lens; Llama-3.1 and Qwen2.5-7B use Neuronpedia's public ones
  [ -f "lenses/$m/lens.pt" ] && { echo "$(date -Is) SKIP $m, lens exists"; continue; }
  echo "$(date -Is) START $m"
  $PY fit_lens.py --model "$m" --n-prompts 40 --dim-batch 8 > "logs_p7_fit_$m.log" 2>&1
  echo "$(date -Is) END $m rc=$?"
done
echo "$(date -Is) CHAIN DONE"
