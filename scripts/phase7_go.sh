#!/usr/bin/env bash
# 🎚️ Phase 7: run every model whose lens is ready, then let the lens fits carry on where they stopped.
# One card, so the fit steps aside first (it saves every 5 prompts and resumes).
cd /home/Ace/vspace-jlens || exit 1
source hf_env.sh; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
PY=/home/codex/venv/bin/python3
$PY p7_check_stimuli.py || { echo "STIMULI NOT CLEAN, stopping"; exit 1; }
pgrep -f '^bash phase7_fit_chain.sh' | xargs -r kill
pgrep -f '^/home/codex/venv/bin/python3 fit_lens.py' | xargs -r kill
sleep 8
declare -A LENS=([llama3-8b-instruct]=llama3-8b-instruct [llama3.1-8b-instruct]=llama3.1-8b-instruct_np [qwen2.5-7b-instruct]=qwen2.5-7b-instruct_np [dolphin2.9-llama3-8b]=dolphin2.9-llama3-8b [dolphin2.8-mistral-7b]=dolphin2.8-mistral-7b)
for m in llama3-8b-instruct llama3.1-8b-instruct qwen2.5-7b-instruct dolphin2.9-llama3-8b dolphin2.8-mistral-7b; do
  t=${LENS[$m]}
  [ -f "lenses/$t/lens.pt" ] || { echo "$(date -Is) WAIT $m: no lens yet"; continue; }
  [ -f "results/phase7_raw_$m.npz" ] && { echo "$(date -Is) SKIP $m: done"; continue; }
  echo "$(date -Is) START $m"
  $PY phase7_run.py --model "$m" > "logs_p7_run_$m.log" 2>&1; echo "$(date -Is) RUN $m rc=$?"
  $PY eval_lens.py --model "$m" --lens-from "$t" > "logs_p7_eval_$m.log" 2>&1; echo "$(date -Is) EVAL $m rc=$?"
done
$PY phase7_analyze.py results/phase7_raw_*.json > PHASE7_VERDICTS.txt 2>&1; echo "$(date -Is) ANALYZE rc=$?"
nohup setsid bash phase7_fit_chain.sh >> logs_p7_chain.log 2>&1 < /dev/null &
echo "$(date -Is) GO DONE"
