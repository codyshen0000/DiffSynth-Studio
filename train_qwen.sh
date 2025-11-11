export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

accelerate launch  --multi_gpu --num_processes=8 --num_machines=1 examples/qwen_image/model_training/train.py \
  --dataset_base_path '' \
  --dataset_metadata_path '/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/combined_metadata.jsonl' \
  --data_file_keys "image,kontext_images" \
  --extra_inputs "kontext_images" \
  --max_pixels 1048576 \
  --dataset_repeat 3 \
  --model_paths '[
[
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/transformer/diffusion_pytorch_model-00001-of-00009.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/transformer/diffusion_pytorch_model-00002-of-00009.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/transformer/diffusion_pytorch_model-00003-of-00009.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/transformer/diffusion_pytorch_model-00004-of-00009.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/transformer/diffusion_pytorch_model-00005-of-00009.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/transformer/diffusion_pytorch_model-00006-of-00009.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/transformer/diffusion_pytorch_model-00007-of-00009.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/transformer/diffusion_pytorch_model-00008-of-00009.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/transformer/diffusion_pytorch_model-00009-of-00009.safetensors"
],
[
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/text_encoder/model-00001-of-00004.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/text_encoder/model-00002-of-00004.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/text_encoder/model-00003-of-00004.safetensors",
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/text_encoder/model-00004-of-00004.safetensors"
],
[
"/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/vae/diffusion_pytorch_model.safetensors"
]
]' \
  --learning_rate 1e-4 \
  --num_epochs 10 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Qwen-Image-Edit_lora128" \
  --lora_base_model "dit" \
  --lora_target_modules "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,to_out.0,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1" \
  --lora_rank 128 \
  --use_gradient_checkpointing \
  --dataset_num_workers 8 \
  --find_unused_parameters \
  --tokenizer_path "/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/tokenizer" \
  --processor_path "/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/Qwen/Qwen-Image-Edit/processor" \
  # --lora_checkpoint "/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/models/train/Qwen-Image-Edit-2509_lora128/epoch-0.safetensors" \
  