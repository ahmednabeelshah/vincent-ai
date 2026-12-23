#!/usr/bin/env bash
# One evaluation job on a throwaway runner: engine, pinned model, local server, harness, grading. No secrets in scope.
# Env: ARM ENGINE(openset|llama) MODEL_ID MODEL_REPO MODEL_REV MODEL_FILE MODEL_SHA256 SHARD SHARDS LIMIT REASONING EXTRAS MAX_TOKENS TEMPLATE_KWARGS
set -euo pipefail
ROOT=$PWD
OUT=$ROOT/out; mkdir -p "$OUT" "$HOME/work"
OPENSET_SHA=e817f14b0a6cf2f8678f19e978cc237fc1e25474
LLAMA_TAG=b13639
T0=$(date +%s)
sudo rm -rf /usr/share/dotnet /opt/ghc /usr/local/lib/android /opt/hostedtoolcache/CodeQL /usr/local/share/boost /usr/local/.ghcup /usr/share/swift
sudo docker image prune -af >/dev/null 2>&1 || true
# pull the sandbox image before any model output exists; fail the job if the sandbox cannot run
python3 -c 'from vincent.security import container_jail as j; print(j.IMAGE)' | xargs docker pull -q
python3 -c 'import tempfile; from vincent.security import container_jail as j; assert j.run(tempfile.mkdtemp(), ["python", "-c", "print(1)"], timeout=60).stdout == "1\n"'
sudo apt-get update -qq && sudo apt-get install -y -qq aria2 ninja-build >/dev/null
git clone -q https://github.com/opensetlabs/openset-llm "$HOME/work/openset"
git -C "$HOME/work/openset" checkout -q $OPENSET_SHA
cd "$HOME/work"
if [ "$ENGINE" = openset ]; then
  (cd openset && { ./install.sh --prebuilt --model "$MODEL_ID" || ./install.sh --model "$MODEL_ID"; }) 2>&1 | tail -20
  MODEL_PATH=$(find "$HOME/.openset-llm/models" -name model.gguf | head -1)
  (cd openset && ./serve --model "$MODEL_ID" --ctx 8192 --no-webui --port 8080 > "$OUT/server.log" 2>&1) &
else
  git init -q llama && git -C llama fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "refs/tags/$LLAMA_TAG" && git -C llama checkout -q FETCH_HEAD
  cmake -S llama -B llama/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null
  cmake --build llama/build --target llama-server -j "$(nproc)" >/dev/null
  aria2c -q -x 8 -s 8 --file-allocation=none --checksum=sha-256="$MODEL_SHA256" -o "$MODEL_FILE" \
    "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$MODEL_FILE"
  MODEL_PATH=$HOME/work/$MODEL_FILE
  # repacking would copy the whole file into anonymous memory; keep the weights memory mapped
  LLAMA_ARG_REPACK=0 ./llama/build/bin/llama-server -m "$MODEL_PATH" -c 8192 -np 1 -t "$(nproc)" --jinja --cache-ram 0 \
    --chat-template-kwargs "$TEMPLATE_KWARGS" --host 127.0.0.1 --port 8080 > "$OUT/server.log" 2>&1 &
fi
READY=$(date +%s)
for i in $(seq 1 360); do
  curl -sf -m 5 http://127.0.0.1:8080/health >/dev/null && break
  pgrep -x llama-server >/dev/null || { [ "$i" -gt 12 ] && break; }
  sleep 5
done
curl -sf -m 5 http://127.0.0.1:8080/health >/dev/null || { echo "server did not start"; tail -60 "$OUT/server.log"; exit 1; }
LOAD=$(( $(date +%s) - READY ))
PID=$(pgrep -x llama-server | head -1)
( anon=0; rss=0; flt=0
  while kill -0 "$PID" 2>/dev/null; do
    a=$(awk '/^RssAnon:/ {print $2}' /proc/$PID/status 2>/dev/null || echo 0); r=$(awk '/^VmRSS:/ {print $2}' /proc/$PID/status 2>/dev/null || echo 0)
    flt=$(awk '{print $12}' /proc/$PID/stat 2>/dev/null || echo $flt)
    [ "${a:-0}" -gt "$anon" ] && anon=$a; [ "${r:-0}" -gt "$rss" ] && rss=$r
    echo "$anon $rss $flt" > "$OUT/mem.txt"; sleep 2
  done ) &
SPENT=$(( $(date +%s) - T0 ))
python3 "$ROOT/experiments/openset/harness.py" --arm "$ARM" --openset "$HOME/work/openset" --out "$OUT" --shard "$SHARD" --shards "$SHARDS" \
  --limit "$LIMIT" --reasoning "$REASONING" --extras "$EXTRAS" --max-tokens "$MAX_TOKENS" --deadline $(( 20400 - SPENT ))
read -r ANON RSS FLT < "$OUT/mem.txt"
ARM=$ARM ENGINE=$ENGINE MODEL_PATH=$MODEL_PATH LOAD=$LOAD ANON=$ANON RSS=$RSS FLT=$FLT python3 - "$OUT" <<'PY'
import json, os, re, sys
out = sys.argv[1]
log = open(out + "/server.log", errors="replace").read()
cpu = open("/proc/cpuinfo").read()
e = os.environ
acc = [(int(a), int(g)) for a, g in re.findall(r"draft acceptance = [0-9.]+ \(\s*(\d+) accepted /\s*(\d+) generated", log)]
json.dump({"engine": e["ENGINE"], "cpu": re.search(r"model name\s*:\s*(.+)", cpu).group(1), "avx512_vnni": int(" avx512_vnni" in cpu),
           "threads_logical": os.cpu_count(), "model_bytes": os.path.getsize(os.path.realpath(e["MODEL_PATH"])), "load_seconds": int(e["LOAD"]),
           "peak_rss_anon_gib": round(int(e["ANON"]) / 1048576, 2), "peak_rss_gib": round(int(e["RSS"]) / 1048576, 2), "major_faults": int(e["FLT"]),
           "draft_accepted": sum(a for a, _ in acc), "draft_generated": sum(g for _, g in acc)}, open(out + "/server.json", "w"), indent=1)
PY
kill "$PID" || true
(cd "$ROOT" && python3 experiments/openset/grade.py "$HOME/work/openset/bench" "$OUT") > "$OUT/graded.jsonl"
grep -E 'serving on|error|out of memory' "$OUT/server.log" | head -5 || true
tail -c 6000 "$OUT/server.log" > "$OUT/server.tail" && mv "$OUT/server.tail" "$OUT/server.log"
rm -f "$OUT/mem.txt"
