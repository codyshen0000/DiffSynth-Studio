import torch
import torch
from diffsynth.pipelines.flux_image_new import FluxImagePipeline, ModelConfig
from diffusers.utils import load_image
from PIL import Image
import numpy as np


import os
import argparse
import re
import itertools
from datetime import datetime

def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', s)]

def list_images(dir_path):
    exts = {'.png', '.jpg', '.jpeg', '.webp'}
    if not os.path.isdir(dir_path):
        return []
    files = [os.path.join(dir_path, f) for f in os.listdir(dir_path)
             if os.path.splitext(f)[1].lower() in exts]
    files.sort(key=natural_key)
    return files

def list_prompts(dir_path):
    exts = {'.txt'}
    if not os.path.isdir(dir_path):
        return []
    files = [os.path.join(dir_path, f) for f in os.listdir(dir_path)
             if os.path.splitext(f)[1].lower() in exts]
    files.sort(key=natural_key)
    return files

def find_reference_dirs(data_root):
    ref_dirs = []
    i = 1
    while True:
        current_ref_dir = os.path.join(data_root, f'reference{i}')
        if os.path.isdir(current_ref_dir):
            ref_dirs.append(current_ref_dir)
            i += 1
        else:
            break
    return ref_dirs

# --- 预处理工具：扣图 + 头部裁剪 + 尺寸对齐 ---
def _align_to_16(n: int) -> int:
    return (n + 15) // 16 * 16

def _is_image_blank(pil_img: Image.Image, threshold=10) -> bool:
    gray = pil_img.convert("L")
    return np.array(gray).std() < threshold

def _detect_head_crop(pil_img: Image.Image, yolo_model, expand=0.1):
    if yolo_model is None:
        return None
    try:
        # 延迟引入，避免未安装时报 ImportError
        from ultralytics.engine.results import Results  # 仅用于类型提示
        res = yolo_model.predict(pil_img, verbose=False)[0]  # type: ignore
        if res.boxes is None or len(res.boxes) == 0:
            return None
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        best = int(confs.argmax())
        x1, y1, x2, y2 = boxes[best].astype(int)

        w, h = pil_img.size
        dx, dy = int((x2 - x1) * expand), int((y2 - y1) * expand)
        x1 = max(0, x1 - dx); y1 = max(0, y1 - dy)
        x2 = min(w, x2 + dx); y2 = min(h, y2 + dy)
        return pil_img.crop((x1, y1, x2, y2))
    except Exception:
        return None

class Preprocessor:
    def __init__(self, device="cuda", yolo_model_path=None, ben2_ckpt=None, head_expand=0.1):
        self.device = device
        self.head_expand = head_expand
        self.yolo = None
        self.segment = None  # callable: PIL -> PIL

        # 尝试加载 YOLO（用于人脸头部裁剪）
        if yolo_model_path:
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(yolo_model_path)
            except Exception as e:
                print(f"[预处理] 警告：YOLO 加载失败（{e}），将跳过头部裁剪。")

        # 尝试加载 BEN2（用于扣图）
        if ben2_ckpt:
            try:
                from BEN2 import BEN_Base
                ben2 = BEN_Base()
                ben2.loadcheckpoints(ben2_ckpt)
                ben2.to(device)
                self.segment = ben2.inference
            except Exception as e:
                print(f"[预处理] 警告：BEN2 加载失败（{e}），将跳过扣图。")

    def apply(self, img: Image.Image, mode: str, ref_idx: int) -> Image.Image:
        """
        mode:
          - 'none'                 : 不做预处理
          - 'head'                 : 仅在人脸上做头部裁剪（默认只对非背景参考图，即 ref_idx>0）
          - 'segment'              : 仅扣图（BEN2）
          - 'segment_then_head'    : 先扣图再头部裁剪
        """
        if mode == "none":
            return img

        out = img

        # 仅对非背景参考图做头部裁剪（背景通常保留场景）
        do_head = mode in ["head", "segment_then_head"]
        do_seg = mode in ["segment", "segment_then_head"]

        # 扣图
        if do_seg and self.segment is not None:
            try:
                seg = self.segment(out, refine_foreground=False)
                if isinstance(seg, Image.Image) and not _is_image_blank(seg):
                    out = seg
            except Exception:
                pass

        # 头部裁剪
        if do_head and self.yolo is not None:
            cropped = _detect_head_crop(out, self.yolo, expand=self.head_expand)
            if cropped is None:
                return out
        return cropped

def main():
    parser = argparse.ArgumentParser(description="FLUX Kontext 批量测试脚本")
    parser.add_argument('--model_dir', type=str, default='/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/black-forest-labs/FLUX.1-Kontext-dev', help='模型目录')
    parser.add_argument('--data_root', type=str, default='/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/real_data_processed', help='数据根目录，包含referenceX和captions子目录')
    parser.add_argument('--output_dir', type=str, default='./results/outputs-xxx', help='输出目录')
    parser.add_argument('--mode', type=str, choices=['zip', 'cartesian'], default='zip', help='配对模式：zip按索引一一对应；cartesian 笛卡尔积全组合')
    parser.add_argument('--max_images', type=int, default=None, help='最多处理多少组（可用于快速测试）')
    # parser.add_argument('--prompt_dir', type=str, default=None, help='提示词目录，如果未指定，则默认为data_root/captions')
    parser.add_argument('--guidance_scale', type=float, default=3.5)
    parser.add_argument('--steps', type=int, default=28)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--lora_path', type=str, default=None, help='LoRA 权重路径（可选）')
    parser.add_argument('--lora_name', type=str, default='lora', help='LoRA 适配器名称')
    parser.add_argument('--lora_weight', type=float, default=1.0, help='LoRA 权重')
    parser.add_argument('--enable_preprocess', action='store_true', default=True, help='是否启用图像预处理')
    parser.add_argument('--preproc_mode', type=str, choices=['none','head','segment','segment_then_head'], default='segment_then_head', help='预处理模式')
    parser.add_argument('--yolo_model', type=str, default='/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/deepghs/yolo-face/yolov11l-face/model.pt', help='YOLO 人脸模型路径')
    parser.add_argument('--ben2_ckpt', type=str, default='/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/models/BEN2_Base.pth', help='BEN2 权重路径（扣图）')
    parser.add_argument('--head_expand', type=float, default=0.4, help='头部裁剪框扩边比例')
    parser.add_argument('--out_height', type=int, default=1184, help='输出高度（将对齐到16的倍数）')
    parser.add_argument('--out_width', type=int, default=864, help='输出宽度（将对齐到16的倍数）')
    args = parser.parse_args()

    preproc = None
    if args.enable_preprocess:
        print('crop face ...')
        preproc = Preprocessor(
            device=args.device,
            yolo_model_path=args.yolo_model,
            ben2_ckpt=args.ben2_ckpt,
            head_expand=args.head_expand
        )

    # 统一输出尺寸并对齐到16的倍数
    out_h = _align_to_16(args.out_height)
    out_w = _align_to_16(args.out_width)

    # 发现并加载所有 referenceX 目录下的图片
    ref_dirs = find_reference_dirs(args.data_root)
    if not ref_dirs:
        raise FileNotFoundError(f'在 {args.data_root} 中未找到任何 referenceX 目录')

    all_ref_image_lists = [] # 存储 [{'name': 'reference1', 'paths': [img1, img2]}, {'name': 'reference2', 'paths': [imgA, imgB]}, ...]
    for ref_dir in ref_dirs:
        images = list_images(ref_dir)
        if images:
            all_ref_image_lists.append({'name': os.path.basename(ref_dir), 'paths': images})
        else:
            print(f"警告: 参考图目录 '{ref_dir}' 为空，将跳过。")

    if not all_ref_image_lists:
        raise FileNotFoundError(f'在 {args.data_root} 中所有 referenceX 目录均为空或不存在图片')

    # 加载提示词
    prompt_dir = os.path.join(args.data_root, 'captions')
    prompt_list = list_prompts(prompt_dir)
    if not prompt_list:
        raise FileNotFoundError(f'未找到提示词：{prompt_dir}')

    # 准备用于组合的列表
    # image_source_lists_for_product: [ [ref1_img1, ref1_img2], [ref2_img1, ref2_img2], ... ]
    image_source_lists_for_product = [item['paths'] for item in all_ref_image_lists]
    image_source_names = [item['name'] for item in all_ref_image_lists]


    if args.mode == 'zip':
        # 使用 zip_longest 以最长列表为基准进行组合，不足的用 None 填充
        # lists_to_zip 包含了所有参考图列表和提示词列表
        lists_to_zip = image_source_lists_for_product + [prompt_list]
        combos = list(itertools.zip_longest(*lists_to_zip, fillvalue=None))

    else: # cartesian mode
        # 对所有图片列表和提示词列表进行笛卡尔积组合
        lists_to_product = image_source_lists_for_product + [prompt_list]
        combos = list(itertools.product(*lists_to_product))

    if args.max_images is not None:
        combos = combos[:args.max_images]

    out_dir = args.output_dir or os.path.join('./outputs', f'flux_kontext_batch_{datetime.now().strftime("%Y%m%d-%H%M%S")}')
    os.makedirs(out_dir, exist_ok=True)

    pipe = FluxImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        # model_configs=[
        #     ModelConfig(local_model_path='/mnt/data/0/user_workspace/shensheng/models/hub',model_id="black-forest-labs/FLUX.1-Kontext-dev", origin_file_pattern="flux1-kontext-dev.safetensors"),
        #     ModelConfig(local_model_path='/mnt/data/0/user_workspace/shensheng/models/hub',model_id="black-forest-labs/FLUX.1-Kontext-dev", origin_file_pattern="text_encoder/model.safetensors"),
        #     ModelConfig(local_model_path='/mnt/data/0/user_workspace/shensheng/models/hub',model_id="black-forest-labs/FLUX.1-Kontext-dev", origin_file_pattern="text_encoder_2/"),
        #     ModelConfig(local_model_path='/mnt/data/0/user_workspace/shensheng/models/hub',model_id="black-forest-labs/FLUX.1-Kontext-dev", origin_file_pattern="ae.safetensors"),
        # ],

        model_configs=[
                # DiT
                ModelConfig(path=os.path.join(args.model_dir, "flux1-kontext-dev.safetensors")),
                # Text Encoder 1
                ModelConfig(path=os.path.join(args.model_dir, "text_encoder", "model.safetensors")),
                # Text Encoder 2（HuggingFace 风格目录，包含 config.json 与分片权重）
                ModelConfig(path=os.path.join(args.model_dir, "text_encoder_2")),
                # VAE
                ModelConfig(path=os.path.join(args.model_dir, "ae.safetensors")),
            ],
    )
    
    # pipe.load_lora(pipe.dit, "models/train/FLUX.1-Kontext-dev_lora/epoch-0.safetensors", alpha=1)
    if args.lora_path:
        
        pipe.load_lora(pipe.dit, args.lora_path, alpha=args.lora_weight)


    pipe.to(args.device)

    print(f'共计 {len(combos)} 组，将输出到: {os.path.abspath(out_dir)}')

    for i, combo in enumerate(combos, 1):
        # combo 格式: (ref1_path, ref2_path, ..., prompt_path)

        # 提取提示词
        current_prompt_path = combo[-1]
        if current_prompt_path is None:
            print(f"警告: 组合 {i} 没有对应的提示词，跳过。")
            prompt = 'combine these component'
        with open(current_prompt_path, 'r', encoding='utf-8') as f:
            prompt = f.read()

        # 动态加载参考图片
        loaded_images = []
        out_name_parts = []

        # 遍历组合中的每个图片路径（除了最后一个，即提示词）
        for ref_idx, img_path in enumerate(combo[:-1]):
            if img_path is not None:  # 只有当图片路径不为空时才加载
                img = load_image(img_path).convert('RGB')

                # 预处理：扣图 / 头部裁剪
                if preproc is not None:
                    img = preproc.apply(img, mode=args.preproc_mode, ref_idx=ref_idx)

                # 统一尺寸到 16 的倍数（并保持各参考图一致的 H/W），避免 patchify 报错
                # img = img.resize((out_w, out_h), resample=Image.BICUBIC)

                if ref_idx == 0:  # 背景参考
                    out_name_parts.append(os.path.splitext(os.path.basename(img_path))[0])
                else:            # 后续参考（如脸部、服装）
                    out_name_parts.append(f'{image_source_names[ref_idx]}-{os.path.splitext(os.path.basename(img_path))[0]}')

                loaded_images.append(img)

        if not loaded_images:
            print(f"警告: 组合 {i} 没有可加载的参考图片，跳过。")
            continue

        result = pipe(
            kontext_images=loaded_images, # 动态图片列表
            prompt=prompt+', Ensure consistency of character identity',
            height=out_h,
            width=out_w,
            num_inference_steps=args.steps,
            seed=42,
            embedded_guidance=args.guidance_scale,
            kontext_scale=[3.0],
            # ref_scales=[1.0],
        )

        # 构建输出文件名
        out_name_suffix = '__'.join(out_name_parts)
        out_name = f'{i:04d}_{out_name_suffix}.webp'

        out_path = os.path.join(out_dir, out_name)
        result.save(out_path)
        print(f'[{i}/{len(combos)}] 保存: {out_path}')

if __name__ == '__main__':
    main()