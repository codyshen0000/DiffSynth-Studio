CUDA_VISIBLE_DEVICES=0 python test_pos2.py \
    --model_dir  '/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/black-forest-labs/FLUX.1-Kontext-dev'\
    --data_root "/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/online_cases/写实数据集/all" \
    --output_dir ./results/new_chinese/eval_online_cases/flux_all_lora128-3wdata-newposition2_epoch-4-refscale3-cfgscale2 --mode zip  --guidance_scale 3.5 --steps 28 \
    --lora_path '/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/models/train/FLUX.1-Kontext-dev_lora128-3wdata-newposition2/epoch-4.safetensors' \
    --lora_weight 1.0 \
    --cfg_scale 2 \
    --out_height 1152 \
    --out_width 896 \
    --enable_preprocess \

# # --- 配置 ---
# # 请设置您希望使用的 GPU 数量
# NUM_GPUS=8
# # 例如，设置为 2 将会使用 GPU 0 和 GPU 1。

# # --- 脚本主体 ---
# BASE_DATA_DIR="/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/new_chinese"
# # 查找所有需要处理的子文件夹（深度为2的目录），这种方法可以正确处理带空格的路径
# mapfile -t DATA_DIRS < <(find "$BASE_DATA_DIR" -mindepth 2 -maxdepth 2 -type d)

# GPU_IDX=0

# # 遍历所有找到的文件夹并启动处理任务
# for DATA_ROOT in "${DATA_DIRS[@]}"; do
#     DIR_NAME=$(basename "$DATA_ROOT")
#     # 将目录名中的空格替换为下划线，避免输出目录也包含空格
#     DIR_NAME_SAFE=${DIR_NAME// /_}
#     OUTPUT_DIR="./results/new_chinese/eval/flux_${DIR_NAME_SAFE}_lora128-3wdata-newposition_epoch-3-refscale3"
    
#     echo "准备在 GPU $GPU_IDX 上处理目录: $DATA_ROOT"
#     echo "结果将输出到: $OUTPUT_DIR"
    
#     # 在后台启动 Python 脚本
#     CUDA_VISIBLE_DEVICES=$GPU_IDX python test_pos.py \
#         --model_dir  '/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/black-forest-labs/FLUX.1-Kontext-dev'\
#         --data_root "$DATA_ROOT" \
#         --output_dir "$OUTPUT_DIR" \
#         --mode zip \
#         --cfg_scale 1 \
#         --guidance_scale 3.5 \
#         --steps 30 \
#         --lora_path '/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/models/train/FLUX.1-Kontext-dev_lora128-3wdata-newposition/epoch-3.safetensors' \
#         --lora_weight 1.0 \
#         --out_height 1152 \
#         --out_width 896 \
#         --enable_preprocess &

#     # 切换到下一个 GPU
#     GPU_IDX=$(( (GPU_IDX + 1) % NUM_GPUS ))
    
#     # 如果所有 GPU 都已分配任务，则等待它们全部完成后再继续分配
#     if [[ $GPU_IDX -eq 0 ]]; then
#         wait
#         echo "一批任务已完成，开始下一批..."
#     fi
# done

# # 等待最后一批（可能未占满所有GPU）的任务执行完毕
# wait

# echo "所有任务已全部完成！"