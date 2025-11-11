import torch
import torch
from diffsynth.pipelines.flux_image_new import FluxImagePipeline, ModelConfig
from diffusers.utils import load_image
from PIL import Image
import numpy as np
from BEN2 import BEN_Base
# token = "***REMOVED_TOKEN***"
import os
import argparse
import re
import itertools
from datetime import datetime
import sys
import json
# 将 head_extractor 添加到 Python 路径
# 假设 head_extractor 与 DiffSynth-Studio 在同一个父目录下
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../head_extractor/src')))
# 定义你的模块所在的根目录
module_path = '/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/head_extractor/src'

# 检查路径是否已经存在，如果存在先移除，避免重复添加
if module_path in sys.path:
    sys.path.remove(module_path)

# 将你的路径插入到 sys.path 列表的最前面
sys.path.insert(0, module_path)
from head_extractor import ProcessorPipeline as HeadExtractor
from head_extractor.processor import TaskType
import head_extractor
print(f"成功导入 'head_extractor' 模块，路径为: {head_extractor.__file__}")

ben2 = BEN_Base()
ben2.loadcheckpoints('/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/models/BEN2_Base.pth')
ben2.to('cuda')
# except ImportError as e:
#     print(f"错误: 无法导入 HeadExtractor。请确保 head_extractor 项目存在于正确的位置。({e})")
#     sys.exit(1)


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

# --- 预处理工具 ---
def _align_to_16(n: int) -> int:
    return (n + 15) // 16 * 16

class HeadPreprocessor:
    """
    使用 HeadExtractor 进行预处理。
    如果检测到头部，则裁剪头部并放置在白色背景上。
    如果未检测到，则返回原始图像。
    """
    def __init__(self, device="cuda", head_expand=0.4):
        self.device = device
        self.head_expand = head_expand
        self.extractor = None
        try:
            # HeadExtractor 会使用其内部定义的默认模型路径
            self.extractor = HeadExtractor.load()
            print("[预处理] HeadExtractor 初始化成功。")
        except Exception as e:
            print(f"[预处理] 警告：HeadExtractor 初始化失败 ({e})，预处理将被禁用。")

    def apply(self, img: Image.Image) -> Image.Image:
        if self.extractor is None:
            return img.convert("RGB")

        # 使用 head_extractor 裁剪头部，返回带透明通道的 RGBA 图像
        cropped_rgba = self.extractor.extract(
            task_type=TaskType.head_plus_shoulders,
            image=img,
            output_mode='RGB',
            pad2square=False
        )
        # import pdb; pdb.set_trace()
        # cropped_rgba.save('tmp.webp')
        if cropped_rgba is None:
            # 未检测到头部，返回原始图像
            return img.convert("RGB")
        else:
            # 检测到头部，将其粘贴到白色背景上
            if cropped_rgba.mode != 'RGBA':
                return cropped_rgba.convert("RGB")

            white_bg = Image.new("RGB", cropped_rgba.size, (255, 255, 255))
            # 使用图像自身的 alpha 通道作为蒙版
            white_bg.paste(cropped_rgba, mask=cropped_rgba.split()[3])
            return white_bg

def remove_background(img: Image.Image) -> Image.Image:
    return ben2.inference(img)

def main():
    parser = argparse.ArgumentParser(description="FLUX Kontext 批量测试脚本")
    parser.add_argument('--model_dir', type=str, default='/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/black-forest-labs/FLUX.1-Kontext-dev', help='模型目录')
    parser.add_argument('--data_root', type=str, default='/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/real_data_processed', help='数据根目录，包含referenceX和captions子目录')
    parser.add_argument('--output_dir', type=str, default='./results/outputs-xxx', help='输出目录')
    parser.add_argument('--mode', type=str, choices=['zip', 'cartesian'], default='zip', help='配对模式：zip按索引一一对应；cartesian 笛卡尔积全组合')
    parser.add_argument('--max_images', type=int, default=None, help='最多处理多少组（可用于快速测试）')
    
    # parser.add_argument('--prompt_dir', type=str, default=None, help='提示词目录，如果未指定，则默认为data_root/captions')
    parser.add_argument('--guidance_scale', type=float, default=3.5)
    parser.add_argument('--cfg_scale', type=float, default=1)
    parser.add_argument('--steps', type=int, default=28)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--lora_path', type=str, default=None, help='LoRA 权重路径（可选）')
    parser.add_argument('--lora_name', type=str, default='lora', help='LoRA 适配器名称')
    parser.add_argument('--lora_weight', type=float, default=1.0, help='LoRA 权重')
    parser.add_argument('--enable_preprocess', action='store_true', help='启用头部提取预处理')
    parser.add_argument('--head_expand', type=float, default=0.4, help='头部裁剪框扩边比例')
    parser.add_argument('--out_height', type=int, default=None, help='输出高度（将对齐到16的倍数）')
    parser.add_argument('--out_width', type=int, default=None, help='输出宽度（将对齐到16的倍数）')
    args = parser.parse_args()

    preproc = None
    if args.enable_preprocess:
        print('[预处理] 启用头部提取...')
        preproc = HeadPreprocessor(
            device=args.device,
            head_expand=args.head_expand
        )

    # 统一输出尺寸并对齐到16的倍数
    out_h = _align_to_16(args.out_height) if args.out_height is not None else None
    out_w = _align_to_16(args.out_width) if args.out_width is not None else None

    # 发现并加载所有 referenceX 目录下的图片
    ref_dirs = find_reference_dirs(args.data_root)
    if not ref_dirs:
        raise FileNotFoundError(f'在 {args.data_root} 中未找到任何 referenceX 目录')

    # 构建所有 referenceX 的文件名映射
    all_ref_maps = {}  # {'reference1': {basename: path}, 'reference2': {basename: path}, ...}
    for ref_dir in ref_dirs:
        ref_name = os.path.basename(ref_dir)
        ref_map = {}
        images = list_images(ref_dir)
        for img_path in images:
            basename = os.path.splitext(os.path.basename(img_path))[0]
            ref_map[basename] = img_path
        if ref_map:
            all_ref_maps[ref_name] = ref_map
        else:
            print(f"警告: 参考图目录 '{ref_dir}' 为空，将跳过。")

    if not all_ref_maps:
        raise FileNotFoundError(f'在 {args.data_root} 中所有 referenceX 目录均为空或不存在图片')

    # 加载提示词
    prompt_dir = os.path.join(args.data_root, 'captions')
    prompt_list = list_prompts(prompt_dir)
    if not prompt_list:
        raise FileNotFoundError(f'未找到提示词：{prompt_dir}')

    # 构建 caption 文件名到路径的映射（去掉扩展名）
    caption_map = {}
    for prompt_path in prompt_list:
        basename = os.path.splitext(os.path.basename(prompt_path))[0]
        caption_map[basename] = prompt_path

    # 按文件名匹配所有 referenceX 和 caption
    # 收集所有出现的 basename
    all_basenames = set()
    all_basenames.update(caption_map.keys())
    for ref_map in all_ref_maps.values():
        all_basenames.update(ref_map.keys())

    # 构建组合
    combos = []
    skipped_items = []
    
    for basename in sorted(all_basenames):
        # 检查是否有 caption
        if basename not in caption_map:
            skipped_items.append({
                'basename': basename,
                'reason': 'No matching caption'
            })
            continue
        
        # 收集所有 referenceX 中该 basename 对应的图片
        ref_paths = []
        ref_names_found = []
        missing_refs = []
        
        # 按 reference1, reference2, ... 的顺序收集
        for ref_name in sorted(all_ref_maps.keys(), key=lambda x: int(re.search(r'\d+', x).group())):
            ref_map = all_ref_maps[ref_name]
            if basename in ref_map:
                ref_paths.append(ref_map[basename])
                ref_names_found.append(ref_name)
            else:
                missing_refs.append(ref_name)
        
        # 如果至少有一个 reference 图片，则创建组合
        if ref_paths:
            combo_item = ref_paths + [caption_map[basename]]
            combos.append({
                'basename': basename,
                'ref_paths': ref_paths,
                'caption_path': caption_map[basename],
                'combo_tuple': tuple(combo_item),
                'found_refs': ref_names_found,
                'missing_refs': missing_refs
            })
        else:
            skipped_items.append({
                'basename': basename,
                'reason': 'No reference images found'
            })

    # 保存跳过信息到 JSON
    skip_info = {
        'total_captions': len(caption_map),
        'total_unique_basenames': len(all_basenames),
        'successful_combos': len(combos),
        'skipped_items': len(skipped_items),
        'skipped_items_list': skipped_items,
        'reference_directories': list(all_ref_maps.keys())
    }
    
    skip_json_path = os.path.join(args.output_dir, 'skip_info.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(skip_json_path, 'w', encoding='utf-8') as f:
        json.dump(skip_info, f, ensure_ascii=False, indent=2)
    
    print(f'\n=== 匹配统计 ===')
    print(f'发现的 reference 目录: {", ".join(all_ref_maps.keys())}')
    print(f'Captions 总数: {len(caption_map)}')
    print(f'唯一文件名总数: {len(all_basenames)}')
    print(f'成功组合: {len(combos)}')
    print(f'跳过的项目: {len(skipped_items)}')
    print(f'跳过信息已保存到: {skip_json_path}\n')
    
    if not combos:
        raise ValueError('没有找到任何有效的组合')
    
    # 转换为简单的 tuple 列表用于后续处理
    # import pdb; pdb.set_trace()
    combos = [c['combo_tuple'] for c in combos]
    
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

        print(f'prompt: {prompt}')
        # 动态加载参考图片
        loaded_images = []
        out_name_parts = []

        # 遍历组合中的每个图片路径（除了最后一个，即提示词）
        for ref_idx, img_path in enumerate(combo[:-1]):
            if img_path is not None:  # 只有当图片路径不为空时才加载
                if ref_idx == 0:  # 背景参考
                    out_name_parts.append(os.path.splitext(os.path.basename(img_path))[0])
                # else:            # 后续参考（如脸部、服装）
                    # out_name_parts.append(os.path.splitext(os.path.basename(img_path))[0])

        # 提前构建输出文件名和路径
        out_name_suffix = '__'.join(out_name_parts)
        out_name = f'{out_name_parts[0]}.webp'
        out_path = os.path.join(out_dir, out_name)

        # 检查文件是否已存在
        if os.path.exists(out_path):
            print(f'[{i}/{len(combos)}] 跳过（文件已存在）: {out_path}')
            continue

        # 文件不存在，开始加载图片并生成
        for ref_idx, img_path in enumerate(combo[:-1]):
            if img_path is not None:
                img = load_image(img_path).convert('RGB')
                # if ref_idx != 1:
                if img_path.find('Self-Portrait') == -1:

                    img = remove_background(img)
                    img.save(f'tmp_{ref_idx}.webp')
                
                    # 预处理：如果启用，则提取头部
                    if preproc is not None: #and ref_idx == 0:
                        img = preproc.apply(img)
                        img.save(f'tmp_{ref_idx}_preproc.webp')

                loaded_images.append(img)

        if not loaded_images:
            print(f"警告: 组合 {i} 没有可加载的参考图片，跳过。")
            continue
        
        if out_h is None:
            out_h = loaded_images[0].height
        if out_w is None:
            out_w = loaded_images[0].width
        
        if len(loaded_images) == 1:
            kontext_scale = [3]
        elif len(loaded_images) == 2:
            kontext_scale = [3, 4]
        elif len(loaded_images) == 3:
            kontext_scale = [3, 4, 5]
        else:
            kontext_scale = [3]

        result = pipe(
            kontext_images=loaded_images,
            prompt=prompt+'masterpiece, best quality, ultra-detailed, hyperrealistic, intricate details, sharp focus,cinematic lighting, professional photography, realistic texture, detailed skin texture,4K, 8K, UHD, photorealistic',
            negative_prompt='''
            worst quality, low quality, blur, low resolution, monochrome, zombie, nsfw, cleavage, watermark, signature, text,
ugly, deformed, mutated, disfigured, bad anatomy, poorly drawn body, poorly drawn hands, malformed hands, missing fingers, extra fingers, fused fingers, extra limbs,
floating, suspended, out of frame, body out of frame, defying gravity
            ''',
            height=out_h,
            width=out_w,
            num_inference_steps=args.steps,
            seed=42,
            embedded_guidance=args.guidance_scale,
            cfg_scale=args.cfg_scale,
            kontext_scale=kontext_scale,
        )

        result.save(out_path)
        print(f'[{i}/{len(combos)}] 保存: {out_path}')

if __name__ == '__main__':
    main()