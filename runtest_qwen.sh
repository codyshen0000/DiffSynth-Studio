# CUDA_VISIBLE_DEVICES=1 python test_qwen2.py \
#     --model_dir  /mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit-2509 \
#     --data_root /mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/online_cases_processed \
#     --output_dir ./results/online_cases_processed/qwen_online_cases_processed_Normal-v1-128-epoch-0-refscale3-neg --mode zip  --cfg_scale 4 --num_inference_steps 40 \
#     --lora_path './models/train/Qwen-Image-Edit-2509_lora128/epoch-0.safetensors' \
#     --lora_weight 1.0 \
#     --out_height 1152 \
#     --out_width 896 \
#     --enable_preprocess \

CUDA_VISIBLE_DEVICES=0 python test_qwen2.py \
    --model_dir  /mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit-2509 \
    --data_root /mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/test_cases_processed \
    --output_dir ./results/real_data_processed/qwenori_test_cases_processed-refscale1 --mode zip  --cfg_scale 4 --num_inference_steps 40 \
    --lora_path '' \
    --lora_weight 1.0 \
    --out_height 896 \
    --out_width 1152 \
    --enable_preprocess \