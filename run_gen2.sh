#!/usr/bin/env bash
set -Eeuo pipefail

# ===== 可按需改这里 =====
PORT=8000
GEN_HTML="/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/gen_html.py"
OUT_DIR="/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/comparison_results/real_data_processed/office_suit"
# 列配置（保持与你的 run_gen.sh 一致）
COL_ARGS=(
  -d "Input:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/new_chinese/all/reference1"
  -d "Pulid:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/new_chinese/eval/pulid_all"
  -d "NanoBanana:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/new_chinese/all/end"
  -d "Ours-3wdata:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/new_chinese/eval/flux_all_lora128-3wdata_epoch-4-refscale3-cfgscale2"
)
# ========================

ensure_cloudflared() {
  if command -v cloudflared >/dev/null 2>&1; then return; fi
  echo "[*] 未检测到 cloudflared，尝试本地安装到 ~/.local/bin ..."
  mkdir -p "$HOME/.local/bin"
  curl -fsSL -o "$HOME/.local/bin/cloudflared" "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
  chmod +x "$HOME/.local/bin/cloudflared"
  export PATH="$HOME/.local/bin:$PATH"
  command -v cloudflared >/dev/null 2>&1 || { echo "❌ cloudflared 安装失败，请手动安装后重试。"; exit 1; }
}

wait_public_url() {
  local log="$1"
  local url=""
  for _ in {1..40}; do
    url="$(grep -Eo 'https://[[:alnum:].-]+\.trycloudflare\.com' "$log" | head -n1 || true)"
    if [[ -n "$url" ]]; then echo "$url"; return 0; fi
    sleep 0.5
  done
  return 1
}

main() {
  command -v python3 >/dev/null 2>&1 || { echo "❌ 未找到 python3"; exit 1; }
  [[ -f "$GEN_HTML" ]] || { echo "❌ 未找到 $GEN_HTML"; exit 1; }

  ensure_cloudflared

  # 端口占用检测（可选）
  if lsof -i :"$PORT" >/dev/null 2>&1; then
    echo "⚠️ 端口 $PORT 已被占用，请修改 PORT 或先释放该端口。"; exit 1
  fi

  # 先启动 Cloudflare 隧道，获取公网 URL
  local log="/tmp/cloudflared_${PORT}.log"
  rm -f "$log"
  echo "[*] 启动 Cloudflare Tunnel -> http://127.0.0.1:${PORT}"
  cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" >"$log" 2>&1 &
  CF_PID=$!
  trap 'kill -TERM "$CF_PID" >/dev/null 2>&1 || true' EXIT INT TERM

  echo "[*] 等待公网 URL ..."
  PUBLIC_URL="$(wait_public_url "$log" || true)"
  if [[ -z "$PUBLIC_URL" ]]; then
    echo "❌ 未能获取公网 URL，日志：$log"
    exit 1
  fi
  echo "✅ 公网 URL: $PUBLIC_URL"

  # 启动可视化生成（使用 --base-url，gen_html.py 将不会再启动 ngrok）
  echo "[*] 运行 gen_html.py ..."
  python3 "$GEN_HTML" -p "$PORT" "${COL_ARGS[@]}" -o "$OUT_DIR" --base-url "$PUBLIC_URL" --match-on basename
}

main "$@"