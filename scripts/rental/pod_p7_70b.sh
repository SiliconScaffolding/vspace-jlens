#!/bin/bash
# 🎁 Christmas Science: runs ON THE RENTED CARD. Reads first, then the frozen Phase 7 runs, then waits to be collected.
# 💸 Two ways to die, both automatic: collected (PULLED), or the deadline. It can never sit and bill.
set -u; mkdir -p /root/run; exec > >(tee -a /root/run/pod.log) 2>&1
source /root/pod_env
die() { echo "[pod] ending: $1 $(date -u)"; for i in 1 2 3 4 5; do
  c=$(curl -s -o /dev/null -w '%{http_code}' --max-time 60 -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'User-Agent: ace-p7/1.0' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID"); echo "[pod] terminate HTTP $c"; [ "$c" = 204 ] && break; sleep 20; done; }
( sleep "$DEADLINE_S"; die "deadline" ) &
R=/home/Ace/vspace-jlens; cd $R; export P6_DTYPE=bf16 HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
echo "[pod] start $(date -u) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
export PIP_BREAK_SYSTEM_PACKAGES=1
stop() { echo "[pod] STOPPED: $1"; touch /root/run/FAILED; for i in $(seq 1 20); do [ -f /root/PULLED ] && break; sleep 15; done; die "$1"; exit 1; }
pip install -q "transformers==4.49.0" "accelerate>=1.2" "huggingface_hub[hf_transfer]<1.0" scipy && pip install -q --no-deps -e $R/jlens-src || stop "setup"
# prove the whole toolbox opens BEFORE paying for a big download
python -c "import torch, jlens, phase7_run; a=torch.randn(64,64,device='cuda',dtype=torch.bfloat16); print('[pod] ready', torch.__version__, float((a@a).float().abs().mean()))" || stop "toolbox"
dl() { python - "$@" <<'X'
import sys
from huggingface_hub import snapshot_download, hf_hub_download
if sys.argv[1] == "weights":
    snapshot_download("unsloth/Llama-3.3-70B-Instruct", revision="99cd0d2c829e92a67c844f9144c2509632e5c87f", local_dir="/root/models/Llama-3.3-70B-Instruct", allow_patterns=["*.safetensors", "*.json"], max_workers=16)
else:
    import os, shutil
    p = hf_hub_download("neuronpedia/jacobian-lens", "llama3.3-70b-it/jlens/Salesforce-wikitext/Llama-3.3-70B-Instruct_jacobian_lens.pt")
    os.makedirs("/home/Ace/vspace-jlens/lenses/llama3.3-70b-instruct_np", exist_ok=True); shutil.copy(p, "/home/Ace/vspace-jlens/lenses/llama3.3-70b-instruct_np/lens.pt")
X
}
dl lens & L=$!; dl weights; wait $L; [ "$(ls /root/models/*/model-*.safetensors 2>/dev/null | wc -l)" = 30 ] && [ -f $R/lenses/llama3.3-70b-instruct_np/lens.pt ] || stop "download"; echo "[pod] downloaded $(date -u) $(du -sh /root/models | cut -f1)"; ls -la $R/lenses/*/
m=llama3.3-70b-instruct
python phase7_signature.py --model $m > /root/run/sig.log 2>&1; echo "[pod] SIGNATURE rc=$? $(date -u)"; tail -2 /root/run/sig.log | cut -c1-600; cp $R/results/phase7_* /root/run/ 2>/dev/null
if python -c "import json,sys;sys.exit(0 if json.load(open('results/phase7_signature_$m.json'))['a_pass'] else 1)"; then
  python phase7_run.py --model $m > /root/run/raw.log 2>&1; echo "[pod] RUN rc=$? $(date -u)"; tail -3 /root/run/raw.log; cp $R/results/phase7_* /root/run/
  python phase7_run.py --model $m --content > /root/run/content.log 2>&1; echo "[pod] CONTENT rc=$? $(date -u)"; cp $R/results/phase7_* /root/run/
else echo "[pod] the lens does not read this copy, so NO nudges"; fi
touch /root/run/FINISHED; echo "[pod] FINISHED $(date -u)"
for i in $(seq 1 60); do [ -f /root/PULLED ] && break; sleep 15; done
die "collected or waited 15 minutes"
