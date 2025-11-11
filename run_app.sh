#!/usr/bin/env bash
set -Eeuo pipefail

# ===== 配置 =====
PORT=7882
GEN_APP="/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/gen_app.py"
COL_ARGS=(
  -d "Input:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/online_cases/写实数据集/all/reference1"
  -d "Input2:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/online_cases/写实数据集/all/reference2"
  -d "Online results:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/online_cases/写实数据集/all/end"
  -d "Ours:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/new_chinese/eval_online_cases/flux_all_lora128-3wdata_epoch-4-refscale3-cfgscale2-2"
  # -d "Ours-pos3:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/new_chinese/eval_online_cases/flux_all_lora128-3wdata-newposition3_epoch-4-refscale3-cfgscale2"
)
# ================

main() {
  command -v python3 >/dev/null 2>&1 || { echo "❌ 未找到 python3"; exit 1; }
  [[ -f "$GEN_APP" ]] || { echo "❌ 未找到 $GEN_APP"; exit 1; }

  # 检查 gradio 是否安装
  echo "[*] 检查依赖..."
  if ! python3 -c "import gradio" 2>/dev/null; then
    echo "[*] 正在安装 Gradio..."
    pip install gradio -q || pip3 install gradio -q
    echo "✅ Gradio 安装完成"
  fi

  echo ""
  echo "=========================================="
  echo "🚀 启动 Gradio 应用（使用内置公网分享）"
  echo "=========================================="
  echo ""
  
  # 直接运行，使用 Gradio 自带的 share 功能
  python3 "$GEN_APP" "${COL_ARGS[@]}" \
    --port "$PORT" \
    --match-on basename \
    --share
}

main "$@"