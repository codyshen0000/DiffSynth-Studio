import gradio as gr
import torch
from diffsynth.pipelines.flux_image_new import FluxImagePipeline, ModelConfig
from PIL import Image
import os
import sys
import shutil
import datetime

# 添加 head_extractor 到路径
module_path = '/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/head_extractor/src'
if module_path not in sys.path:
    sys.path.insert(0, module_path)

from head_extractor import ProcessorPipeline as HeadExtractor
from head_extractor.processor import TaskType
from BEN2 import BEN_Base

# 全局配置
MODEL_DIR = '/mnt/data/0/datasets/iwc_ssd/shensheng/models/hub/black-forest-labs/FLUX.1-Kontext-dev'
LORA_PATH = '/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/models/train/FLUX.1-Kontext-dev_lora128-3wdata/epoch-4.safetensors'
DEFAULT_IMAGE_SRC = '/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/new_chinese/all/reference1/Nanobanana_Fun emoticons_01.png'

# 复制默认图片到当前目录（避免 Gradio 路径问题）
DEFAULT_IMAGE = './default_reference.png'
if os.path.exists(DEFAULT_IMAGE_SRC):
    shutil.copy(DEFAULT_IMAGE_SRC, DEFAULT_IMAGE)

# 默认提示词（两个选项）
DEFAULT_PROMPT_1 = """Generate a photo : A cinematic black-and-white portrait of a man sitting casually yet confidently on the floor against a dark background. He wears a tailored black blazer with sharp lines, a slightly open black shirt with the top two buttons undone, slim-fit tailored trousers, black socks, and polished leather boots, creating a natural and stylish look,One leg is bent casually with his elbow resting naturally on the knee, while the other leg extends slightly forward. His upper body leans forward just a little, effortlessly confident,One hand rests loosely, supported by the arm on his knee, while the other hand rests on his thigh,The blazer and trousers have refined texture, the leather boots are glossy, with enhanced contrast and a high-fashion magazine style"""

DEFAULT_PROMPT_2 = """Studio-style ID photo portrait of a man wearing a tailored black suit jacket with premium glossy fabric and textured details, paired with a black dress shirt underneath with the top two buttons casually unbuttoned, no tie, upper body close-up, standing straight with one hand naturally placed in the pocket, against a plain deep gray background, formal business style with a modern touch"""

# 初始化模型（全局，避免重复加载）
print("🔄 正在加载模型...")
ben2 = BEN_Base()
ben2.loadcheckpoints('/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/models/BEN2_Base.pth')
ben2.to('cuda')

head_extractor = HeadExtractor.load()

pipe = FluxImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(path=os.path.join(MODEL_DIR, "flux1-kontext-dev.safetensors")),
        ModelConfig(path=os.path.join(MODEL_DIR, "text_encoder", "model.safetensors")),
        ModelConfig(path=os.path.join(MODEL_DIR, "text_encoder_2")),
        ModelConfig(path=os.path.join(MODEL_DIR, "ae.safetensors")),
    ],
)

pipe.load_lora(pipe.dit, LORA_PATH, alpha=1.0)
pipe.to("cuda")
print("✅ 模型加载完成！")


def align_to_16(n):
    """对齐到16的倍数"""
    return (n + 15) // 16 * 16


def preprocess_image(img, enable_preprocess=True):
    """预处理图像：去背景和头部提取"""
    # 去背景
    img = ben2.inference(img)
    
    # 头部提取（如果启用）
    if enable_preprocess:
        cropped_rgba = head_extractor.extract(
            task_type=TaskType.head_plus_shoulders,
            image=img,
            output_mode='RGB',
            pad2square=False
        )
        if cropped_rgba is not None:
            if cropped_rgba.mode == 'RGBA':
                white_bg = Image.new("RGB", cropped_rgba.size, (255, 255, 255))
                white_bg.paste(cropped_rgba, mask=cropped_rgba.split()[3])
                img = white_bg
            else:
                img = cropped_rgba.convert("RGB")
    
    return img


def generate_image(
    reference_image,
    prompt,
    height,
    width,
    enable_preprocess,
    guidance_scale,
    cfg_scale,
    steps,
    seed
):
    """生成图像的主函数"""
    if reference_image is None:
        return None, "❌ 请上传参考图片"
    
    if not prompt or prompt.strip() == "":
        return None, "❌ 请输入提示词"
    
    try:
        # 对齐尺寸到16的倍数
        height = align_to_16(height)
        width = align_to_16(width)
        
        status = f"📝 处理中...\n尺寸: {width}x{height}\n预处理: {'启用' if enable_preprocess else '禁用'}"
        
        # 预处理参考图
        ref_img = Image.fromarray(reference_image).convert('RGB')
        processed_img = preprocess_image(ref_img, enable_preprocess)
        
        # 生成图像
        result = pipe(
            kontext_images=[processed_img],
            prompt=prompt+'masterpiece, best quality, ultra-detailed, hyperrealistic, intricate details, sharp focus,cinematic lighting, professional photography, realistic texture, detailed skin texture,4K, 8K, UHD, photorealistic',
            negative_prompt='''
            worst quality, low quality, blur, low resolution, monochrome, zombie, nsfw, cleavage, watermark, signature, text,
ugly, deformed, mutated, disfigured, bad anatomy, poorly drawn body, poorly drawn hands, malformed hands, missing fingers, extra fingers, fused fingers, extra limbs,
floating, suspended, out of frame, body out of frame, defying gravity
            ''',
            height=height,
            width=width,
            num_inference_steps=steps,
            seed=seed if seed >= 0 else None,
            embedded_guidance=guidance_scale,
            cfg_scale=cfg_scale,
            kontext_scale=[3],
        )
        
        # status = f"✅ 生成成功！\n尺寸: {width}x{height}\nSeed: {seed if seed >= 0 else 'Random'}"
        # 在 generate_image 函数中，生成图像后添加：


        # 创建输出目录
        output_dir = "./outputs"
        os.makedirs(output_dir, exist_ok=True)

        # 保存图像
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"generated_{timestamp}_{seed}.png")
        result.save(output_path)

        status = f"✅ 生成成功！\n尺寸: {width}x{height}\nSeed: {seed if seed >= 0 else 'Random'}\n保存路径: {output_path}"
        return result, status
        
    except Exception as e:
        error_msg = f"❌ 生成失败: {str(e)}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return None, error_msg



# 创建 Gradio 界面
with gr.Blocks(title="DreamFluxKontextv1", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Demo 演示
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            # 输入区域
            gr.Markdown("### 📥 输入")
            
            reference_img = gr.Image(
                label="参考图片",
                type="numpy",
                value=DEFAULT_IMAGE if os.path.exists(DEFAULT_IMAGE) else None
            )
            
            # 提示词模板选择
            prompt_template = gr.Radio(
                choices=[
                    ("Black Art 风格（黑白艺术肖像）", "black_art"),
                    ("ID Photo 风格（证件照风格）", "id_photo"),
                    ("自定义", "custom")
                ],
                value="black_art",
                label="提示词模板"
            )
            
            prompt_text = gr.Textbox(
                label="提示词",
                placeholder="描述您想要生成的图像...",
                lines=5,
                value=DEFAULT_PROMPT_1
            )
            
            # 模板切换逻辑
            def update_prompt(template):
                if template == "black_art":
                    return DEFAULT_PROMPT_1
                elif template == "id_photo":
                    return DEFAULT_PROMPT_2
                else:
                    return ""
            
            prompt_template.change(
                fn=update_prompt,
                inputs=[prompt_template],
                outputs=[prompt_text]
            )
            
            with gr.Accordion("⚙️ 高级设置", open=False):
                with gr.Row():
                    out_width = gr.Slider(
                        label="宽度",
                        minimum=512,
                        maximum=1536,
                        step=64,
                        value=896
                    )
                    out_height = gr.Slider(
                        label="高度",
                        minimum=512,
                        maximum=1536,
                        step=64,
                        value=1152
                    )
                
                enable_prep = gr.Checkbox(
                    label="启用头部提取预处理",
                    value=True
                )
                
                guidance = gr.Slider(
                    label="Guidance Scale",
                    minimum=1.0,
                    maximum=10.0,
                    step=0.5,
                    value=3.5
                )
                
                cfg = gr.Slider(
                    label="CFG Scale",
                    minimum=1.0,
                    maximum=5.0,
                    step=0.5,
                    value=2.0
                )
                
                steps_slider = gr.Slider(
                    label="推理步数",
                    minimum=10,
                    maximum=50,
                    step=1,
                    value=28
                )
                
                seed_input = gr.Number(
                    label="随机种子 (-1 为随机)",
                    value=42,
                    precision=0
                )
            
            generate_btn = gr.Button("🚀 生成图像", variant="primary", size="lg")
        
        with gr.Column(scale=1):
            # 输出区域
            gr.Markdown("### 📤 输出")
            
            output_img = gr.Image(label="生成的图像", type="pil")
            status_text = gr.Textbox(
                label="状态",
                lines=3,
                interactive=False
            )
    
    # 绑定生成按钮
    generate_btn.click(
        fn=generate_image,
        inputs=[
            reference_img,
            prompt_text,
            out_height,
            out_width,
            enable_prep,
            guidance,
            cfg,
            steps_slider,
            seed_input
        ],
        outputs=[output_img, status_text]
    )

# 启动应用
if __name__ == "__main__":
    demo.queue(max_size=5)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7865,
        share=True,
        show_error=True,
        # 添加允许的路径，避免路径错误
        allowed_paths=[
            "/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/new_chinese/all/reference1"
        ]
    )