from safetensors.torch import load_file, save_file
from diffsynth.models.lora import FluxLoRAConverter

src = "/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/models/train/FLUX.1-Kontext-dev_lora128/epoch-3.safetensors"
dst = "/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/models/train/FLUX.1-Kontext-dev_lora128/epoch-3.diffsynth.safetensors"

sd = load_file(src)
sd = FluxLoRAConverter.align_to_diffsynth_format(sd)
# 仅保留 LoRA 权重键（DiffSynth 命名）
sd = {k: v for k, v in sd.items() if k.endswith("lora_A.default.weight") or k.endswith("lora_B.default.weight")}
print("num keys:", len(sd))
print("sample keys:", list(sd.keys())[:5])
save_file(sd, dst)
print("saved:", dst)