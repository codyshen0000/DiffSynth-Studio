#!/usr/bin/env python3
"""
使用 Gradio 创建图片对比可视化应用 - 表格展示所有图片
类似 HTML 版本的全部展示模式
"""

import os
import argparse
import gradio as gr
import re

def build_file_map(directory, match_on, skip_pattern=None):
    """扫描目录并根据匹配模式构建一个从 key 到文件名的映射"""
    file_map = {}
    supported_extensions = ('.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp')
    
    try:
        files = [f for f in os.listdir(directory) if f.lower().endswith(supported_extensions)]
    except OSError as e:
        print(f"❌ 无法读取目录 '{directory}': {e}")
        return {}

    if match_on == 'sorted-order':
        files = sorted(files)
    
    skipped_count = 0
    for idx, filename in enumerate(files):
        # 跳过包含特定模式的文件
        if skip_pattern:
            should_skip = False
            for pattern in skip_pattern:
                if pattern in filename:
                    should_skip = True
                    break
            if should_skip:
                skipped_count += 1
                continue
        
        key = None
        if match_on == 'filename':
            key = filename
        elif match_on == 'basename':
            key = os.path.splitext(filename)[0]
        elif match_on == 'numeric-key':
            basename = os.path.splitext(filename)[0]
            numbers = re.findall(r'\d+', basename)
            if numbers:
                key = int(numbers[-1])
        elif match_on == 'sorted-order':
            key = idx
        
        if key is not None:
            if key in file_map:
                print(f"⚠️ 警告: 在目录 '{directory}' 中找到重复的key '{key}'")
            file_map[key] = filename
    
    if skipped_count > 0:
        print(f"   ⏭️  跳过 {skipped_count} 个文件（包含模式: {', '.join(skip_pattern)}）")
    
    return file_map


def create_comparison_app(columns, match_on='basename', image_height=300):
    """创建 Gradio 对比应用 - 表格式全展示"""
    
    # 构建文件映射 - 跳过包含 "Lying In Fluffy" 的文件
    print(f"[*] 正在使用 '{match_on}' 模式扫描文件...")
    # skip_pattern = "Lying In Fluffy"  # 要跳过的模式
    skip_pattern = ["Self-Portrait"]

    column_file_maps = [build_file_map(col['path'], match_on, skip_pattern) for col in columns]
    
    # 获取所有键（以第一列为基准）
    reference_map = column_file_maps[0]
    sorted_keys = sorted(reference_map.keys())
    
    print(f"✅ 找到 {len(sorted_keys)} 组图片")
    
    # 准备图片行数据
    image_rows = []
    for key in sorted_keys:
        ref_filename = reference_map[key]
        row_data = {"filename": ref_filename, "images": []}
        
        for i, col in enumerate(columns):
            current_map = column_file_maps[i]
            if key in current_map:
                filename = current_map[key]
                img_path = os.path.join(col['path'], filename)
                row_data["images"].append(img_path)
            else:
                row_data["images"].append(None)
        
        image_rows.append(row_data)
    
    # 创建 Gradio 界面 - 表格式布局
    with gr.Blocks(
        title="Visual Comparison of Images",
        theme=gr.themes.Soft(),
        css="""
        .image-container {
            border: 1px solid #e0e0e0;
            border-radius: 8px;
            padding: 8px;
            background: white;
        }
        .filename-row {
            background-color: #f8f9fa;
            padding: 12px;
            border-radius: 4px;
            margin: 8px 0;
            font-weight: 500;
            font-size: 0.9em;
            word-break: break-all;
        }
        .header-row {
            background-color: #e9ecef;
            padding: 12px;
            text-align: center;
            font-weight: 600;
            border-radius: 4px;
            margin-bottom: 16px;
        }
        .filename-column {
            min-width: 150px;
            max-width: 250px;
        }
        """
    ) as demo:
        gr.Markdown("# 🖼️ 图片对比查看器")
        gr.Markdown(f"**共 {len(sorted_keys)} 组图片** | **{len(columns)} 列对比**")
        
        # 表头
        with gr.Row():
            with gr.Column(scale=1, min_width=150):
                gr.Markdown("### 文件名", elem_classes="header-row")
            for col in columns:
                with gr.Column(scale=2, min_width=200):
                    gr.Markdown(f"### {col['label']}", elem_classes="header-row")
        
        # 每一行图片对比
        for idx, row in enumerate(image_rows):
            with gr.Row(equal_height=True):
                # 文件名列 - 使用较小的 scale 和固定宽度
                with gr.Column(scale=1, min_width=150, elem_classes="filename-column"):
                    gr.Markdown(
                        f"**#{idx}:** `{row['filename']}`",
                        elem_classes="filename-row"
                    )
                
                # 图片列 - 每列使用相同的 scale
                for img_idx, img_path in enumerate(row["images"]):
                    with gr.Column(scale=2, min_width=200):
                        if img_path and os.path.exists(img_path):
                            gr.Image(
                                value=img_path,
                                label=None,
                                show_label=False,
                                height=image_height,
                                show_download_button=True,
                                container=True,
                                elem_classes="image-container"
                            )
                        else:
                            gr.Markdown(
                                "❌ **图片缺失**",
                                elem_classes="image-container"
                            )
            
            # 每5行添加一个分隔线
            if (idx + 1) % 5 == 0 and idx < len(image_rows) - 1:
                gr.Markdown("---")
        
        # 页脚信息
        gr.Markdown(f"\n---\n**总计**: {len(sorted_keys)} 组图片对比完成")
    
    return demo

def main():
    parser = argparse.ArgumentParser(
        description="使用 Gradio 创建图片对比可视化应用（表格全展示模式）",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "-d", "--dir",
        action="append",
        dest="directories",
        required=True,
        metavar="LABEL:PATH",
        help="指定对比目录，格式: '列标题:目录路径'\n"
             "例如: -d \"Input:/path/to/input\" -d \"Output:/path/to/output\""
    )
    parser.add_argument(
        "--match-on",
        choices=['filename', 'basename', 'numeric-key', 'sorted-order'],
        default='basename',
        help="文件匹配模式 (默认: basename)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Gradio 服务器端口 (默认: 7860)"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="创建 Gradio 公开分享链接（自动穿透）"
    )
    parser.add_argument(
        "--server-name",
        default="0.0.0.0",
        help="服务器监听地址 (默认: 0.0.0.0)"
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=300,
        help="图片显示高度（像素，默认: 300）"
    )
    
    args = parser.parse_args()
    
    # 解析目录参数
    columns = []
    for item in args.directories:
        try:
            label, path = item.split(":", 1)
            if not os.path.isdir(path):
                print(f"❌ 错误: 目录 '{path}' 不存在")
                return 1
            columns.append({"label": label, "path": os.path.abspath(path)})
        except ValueError:
            print(f"❌ 错误: 无效的目录参数格式 '{item}'")
            print("   请使用格式: '标题:路径'")
            return 1
    
    print(f"[*] 准备对比 {len(columns)} 列图片...")
    
    # 创建应用
    demo = create_comparison_app(columns, args.match_on, args.image_height)
    
    # 提取所有图片目录路径（用于 allowed_paths）
    allowed_paths = [col['path'] for col in columns]
    
    # 启动服务器
    print("\n" + "="*50)
    print("🚀 启动 Gradio 应用...")
    print("="*50 + "\n")
    
    demo.launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        show_error=True,
        allowed_paths=allowed_paths  # 添加这一行！
    )


if __name__ == "__main__":
    main()