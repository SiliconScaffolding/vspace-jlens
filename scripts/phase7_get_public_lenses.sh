#!/usr/bin/env bash
# 📥 Lenses other people already fitted, so our card doesn't spend hours remaking them.
# Neuronpedia, same Jacobian-lens library and same Wikipedia corpus as ours. Loaded with weights_only=True (no code runs).
cd /home/Ace/vspace-jlens/lenses || exit 1
B=https://huggingface.co/neuronpedia/jacobian-lens/resolve/main
get() { mkdir -p "$1"; curl -sfL "$B/$2/$3" -o "$1/lens.pt.part" && mv "$1/lens.pt.part" "$1/lens.pt"; curl -sfL "$B/$2/config.yaml" -o "$1/config.yaml"; sha256sum "$1/lens.pt" | tee "$1/SHA256"; }
get llama3.1-8b-instruct_np llama3.1-8b-it/jlens/Salesforce-wikitext Llama-3.1-8B-Instruct_jacobian_lens.pt
get qwen2.5-7b-instruct_np  qwen2.5-7b-it/jlens/Salesforce-wikitext  Qwen2.5-7B-Instruct_jacobian_lens.pt
echo PUBLIC LENSES DONE
