#!/usr/bin/env bash
set -Eeuo pipefail

# ===== 配置 =====
MODEL_FILE="/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/models/train/FLUX.1-Kontext-dev_lora128-3wdata/epoch-4.safetensors"
PORT=8001  # 使用不同的端口避免冲突
# ================

check_file() {
  if [[ ! -f "$MODEL_FILE" ]]; then
    echo "❌ 文件不存在: $MODEL_FILE"
    exit 1
  fi
  local size=$(du -h "$MODEL_FILE" | cut -f1)
  echo "✅ 找到文件: $MODEL_FILE (大小: $size)"
}

wait_public_url() {
  local log="$1"
  local url=""
  for _ in {1..60}; do
    url="$(grep -oP 'https://[a-z0-9]+\.serveo\.net' "$log" | head -n1 || true)"
    if [[ -n "$url" ]]; then echo "$url"; return 0; fi
    sleep 1
  done
  return 1
}

main() {
  check_file
  
  # 检查端口是否被占用
  if lsof -i :"$PORT" >/dev/null 2>&1; then
    echo "⚠️ 端口 $PORT 已被占用，请修改 PORT 或先释放该端口。"
    exit 1
  fi

  # 创建临时目录并创建符号链接
  TEMP_DIR="/tmp/model_share_$$"
  mkdir -p "$TEMP_DIR"
  ln -s "$MODEL_FILE" "$TEMP_DIR/epoch-4.safetensors"
  
  trap 'rm -rf "$TEMP_DIR"; kill $(jobs -p) 2>/dev/null || true' EXIT INT TERM

  # 启动本地 HTTP 服务器
  echo "[*] 在端口 $PORT 启动 HTTP 服务器..."
  python3 -m http.server "$PORT" --directory "$TEMP_DIR" >/dev/null 2>&1 &
  HTTP_PID=$!
  sleep 2

  # 启动 serveo.net SSH 隧道
  local log="/tmp/serveo_${PORT}.log"
  rm -f "$log"
  echo "[*] 启动 Serveo SSH 隧道..."
  
  ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=60 \
      -R 80:localhost:${PORT} serveo.net >"$log" 2>&1 &
  SSH_PID=$!

  echo "[*] 等待公网 URL ..."
  PUBLIC_URL="$(wait_public_url "$log" || true)"
  
  if [[ -z "$PUBLIC_URL" ]]; then
    echo "❌ 未能获取公网 URL，日志："
    cat "$log"
    exit 1
  fi

  local FILE_URL="${PUBLIC_URL}/epoch-4.safetensors"
  
  echo ""
  echo "=========================================="
  echo "🚀 模型文件已可公网访问！"
  echo "=========================================="
  echo ""
  echo "📥 下载链接:"
  echo "   $FILE_URL"
  echo ""
  echo "📋 使用 wget 下载:"
  echo "   wget $FILE_URL"
  echo ""
  echo "📋 使用 curl 下载:"
  echo "   curl -O $FILE_URL"
  echo ""
  echo "=========================================="
  echo "⚠️  按 Ctrl+C 停止服务"
  echo "=========================================="
  echo ""

  # 保持运行
  wait
}

main "$@"