#!/bin/bash
# 分段并行下载 MiniMind 数据集（hf-mirror），下载后用 sha256 校验
set -euo pipefail
D=/home/zhangke/datasets/external/minimind_dataset
N=8
mkdir -p "$D" && cd "$D"
for f in rlaif.jsonl dpo.jsonl agent_rl_math.jsonl pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl; do
  base="https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/$f"
  head=$(curl -sI "$base")
  sha=$(echo "$head" | grep -i '^x-linked-etag' | tr -d '"\r' | awk '{print $2}')
  size=$(echo "$head" | grep -i '^x-linked-size' | tr -d '\r' | awk '{print $2}')
  if [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ]; then echo "== $f 已存在且校验通过，跳过"; continue; fi
  url=$(echo "$head" | grep -i '^location' | tr -d '\r' | awk '{print $2}')
  echo "== $f  $size 字节，$N 段并行  $(date +%T)"
  part=$(( (size + N - 1) / N ))
  pids=()
  for i in $(seq 0 $((N - 1))); do
    s=$((i * part)); e=$((s + part - 1)); [ $e -ge $size ] && e=$((size - 1))
    curl -fsS -L --retry 5 -r $s-$e -o "$f.part$i" "$url" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  cat $(for i in $(seq 0 $((N - 1))); do echo "$f.part$i"; done) > "$f" && rm -f "$f".part*
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "$sha" ] && echo "   sha256 校验通过  $(date +%T)" || { echo "   sha256 不一致！"; exit 1; }
done
ls -la "$D"
echo DONE
