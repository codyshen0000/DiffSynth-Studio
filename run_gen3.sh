#!/usr/bin/env bash
set -Eeuo pipefail

# ===== 可按需改这里 =====
PORT=8000
GEN_HTML="/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/gen_html.py"
OUT_DIR="/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/comparison_results/real_data_processed/office_suit"
COL_ARGS=(
  -d "Input:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/new_chinese/all/reference1"
  -d "Pulid:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/new_chinese/eval/pulid_all"
  -d "NanoBanana:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/new_chinese/all/end"
  -d "Ours-3wdata:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/new_chinese/eval/flux_all_lora128-3wdata_epoch-4-refscale3-cfgscale2"
)
# ========================

ensure_localtunnel() {
  if command -v lt >/dev/null 2>&1; then return; fi
  echo "[*] 未检测到 localtunnel，正在安装..."
  if ! command -v npm >/dev/null 2>&1; then
    echo "❌ 需要先安装 Node.js 和 npm"
    echo "运行: sudo apt-get install nodejs npm"
    exit 1
  fi
  npm install -g localtunnel
  command -v lt >/dev/null 2>&1 || { echo "❌ localtunnel 安装失败"; exit 1; }
}

wait_public_url_lt() {
  local log="$1"
  local url=""
  for _ in {1..40}; do
    url="$(grep -oP 'https://[a-z0-9-]+\.loca\.lt' "$log" | head -n1 || true)"
    if [[ -n "$url" ]]; then echo "$url"; return 0; fi
    sleep 0.5
  done
  return 1
}

main() {
  command -v python3 >/dev/null 2>&1 || { echo "❌ 未找到 python3"; exit 1; }
  [[ -f "$GEN_HTML" ]] || { echo "❌ 未找到 $GEN_HTML"; exit 1; }

  ensure_localtunnel

  if lsof -i :"$PORT" >/dev/null 2>&1; then
    echo "⚠️ 端口 $PORT 已被占用，请修改 PORT 或先释放该端口。"; exit 1
  fi

  # 启动 localtunnel
  local log="/tmp/localtunnel_${PORT}.log"
  rm -f "$log"
  echo "[*] 启动 LocalTunnel -> http://127.0.0.1:${PORT}"
  lt --port "$PORT" >"$log" 2>&1 &
  LT_PID=$!
  trap 'kill -TERM "$LT_PID" >/dev/null 2>&1 || true' EXIT INT TERM

  echo "[*] 等待公网 URL ..."
  PUBLIC_URL="$(wait_public_url_lt "$log" || true)"
  if [[ -z "$PUBLIC_URL" ]]; then
    echo "❌ 未能获取公网 URL，日志：$log"
    exit 1
  fi
  echo "✅ 公网 URL: $PUBLIC_URL"
  echo "⚠️  首次访问可能需要在浏览器中点击 'Continue' 按钮"

  echo "[*] 运行 gen_html.py ..."
  python3 "$GEN_HTML" -p "$PORT" "${COL_ARGS[@]}" -o "$OUT_DIR" --base-url "$PUBLIC_URL" --match-on basename
}

main "$@"