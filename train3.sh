export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

accelerate launch --multi_gpu --num_processes=8 --num_machines=1 examples/flux/model_training/train_ab2.py \
  --output_path "./models/train/FLUX.1-Kontext-dev_lora128-3wdata-newposition2" \
  --dataset_base_path "" \
  --dataset_metadata_path "/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/combined_metadata.jsonl" \
  --data_file_keys "image,kontext_images" \
  --model_paths '["/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/black-forest-labs/FLUX.1-Kontext-dev/flux1-kontext-dev.safetensors","/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/black-forest-labs/FLUX.1-dev/text_encoder/model.safetensors","/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/black-forest-labs/FLUX.1-dev/text_encoder_2/","/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/black-forest-labs/FLUX.1-dev/ae.safetensors"]' \
  --max_pixels 1048576 \
  --learning_rate 1e-4 \
  --dataset_repeat 3 \
  --extra_inputs "kontext_images" \
  --gradient_accumulation_steps 1 \
  --num_epochs 5 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --use_gradient_checkpointing \
  --lora_base_model "dit" \
  --align_to_opensource_format \
  --lora_target_modules "a_to_qkv,b_to_qkv,ff_a.0,ff_a.2,ff_b.0,ff_b.2,a_to_out,b_to_out,proj_out,norm.linear,norm1_a.linear,norm1_b.linear,to_qkv_mlp" \
  --lora_rank 128 \
  --lora_checkpoint "/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/models/train/FLUX.1-Kontext-dev_lora128/epoch-3.safetensors" \
  