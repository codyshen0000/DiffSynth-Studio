import os
import sys
import argparse
import html
import subprocess
import time
import requests
import atexit
import shutil
import re
from urllib.parse import quote

# 全局变量，用于追踪后台进程和临时目录
processes = []
temp_dirs = []

def cleanup():
    """在脚本退出时，终止所有后台进程并删除临时文件"""
    print("\n[*] 正在关闭服务器和 ngrok...")
    for p in processes:
        try:
            p.terminate()
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    
    print("[*] 正在清理临时文件...")
    for temp_dir in temp_dirs:
        try:
            shutil.rmtree(temp_dir)
            print(f"    - 已删除: {temp_dir}")
        except OSError as e:
            print(f"    - 无法删除 {temp_dir}: {e}")
    print("✅ 清理完成。")

atexit.register(cleanup)

def find_executable(name):
    """检查一个程序是否存在于系统的 PATH 中"""
    return shutil.which(name) is not None

def build_file_map(directory, match_on):
    """扫描目录并根据匹配模式构建一个从 key 到文件名的映射。"""
    file_map = {}
    supported_extensions = ('.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp')
    try:
        files = [f for f in os.listdir(directory) if f.lower().endswith(supported_extensions)]
    except OSError as e:
        print(f"❌ 无法读取目录 '{directory}': {e}")
        return {}

    # 如果是 sorted-order 模式，先对文件排序
    if match_on == 'sorted-order':
        files = sorted(files)
    
    for idx, filename in enumerate(files):
        key = None
        if match_on == 'filename':
            key = filename
        elif match_on == 'basename':
            # 新增：使用文件名主体（去掉扩展名）作为key，忽略扩展名差异
            key = os.path.splitext(filename)[0]
        elif match_on == 'numeric-key':
            basename = os.path.splitext(filename)[0]
            numbers = re.findall(r'\d+', basename)
            if numbers:
                # 使用最后一个数字作为key，并转换为整数以便正确排序
                key = int(numbers[-1])
        elif match_on == 'sorted-order':
            # 使用排序后的索引作为key
            key = idx
        
        if key is not None:
            if key in file_map:
                print(f"⚠️ 警告: 在目录 '{directory}' 中找到重复的key '{key}'。将使用文件 '{filename}'。")
            file_map[key] = filename
    return file_map
def start_http_server(directory, port):
    """在后台为指定目录启动一个 Python HTTP 服务器"""
    print(f"[*] 正在临时目录 '{directory}' 中启动本地 HTTP 服务器...")
    try:
        server_process = subprocess.Popen(
            [sys.executable, "-m", "http.server", str(port)],
            cwd=directory, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        processes.append(server_process)
        time.sleep(1)
        if server_process.poll() is not None:
            _, stderr = server_process.communicate()
            print(f"❌ 启动本地 HTTP 服务器失败: {stderr.decode().strip()}")
            sys.exit(1)
        print(f"✅ 本地服务器已在端口 {port} 上运行")
        return server_process
    except Exception as e:
        print(f"❌ 启动本地 HTTP 服务器时发生未知错误: {e}")
        sys.exit(1)

def start_ngrok(port):
    """启动 ngrok 来暴露本地端口并获取公开 URL"""
    if not find_executable("ngrok"):
        print("❌ 错误: 'ngrok' 命令未找到。请确保 ngrok 已安装并已添加到系统的 PATH 环境变量中。")
        sys.exit(1)
    
    print(f"[*] 正在启动 ngrok 来暴露本地端口 {port}...")
    ngrok_process = subprocess.Popen(
        ["ngrok", "http", str(port), "--log=stdout"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True
    )
    processes.append(ngrok_process)
    print("✅ ngrok 进程已启动，正在等待公开 URL...")
    for line in iter(ngrok_process.stdout.readline, ""):
        if "url=" in line:
            try:
                url = line.split("url=")[-1].strip()
                if url.startswith("https://"):
                    print(f"✅ 成功获取 ngrok 公开 URL: {url}")
                    return url
            except IndexError:
                continue
    print("❌ 无法从 ngrok 的输出中获取公开 URL。")
    sys.exit(1)

def create_comparison_html(output_dir, base_url, columns, image_rows, output_filename="index.html"):
    """使用绝对的公开 URL 生成 HTML 对比页面"""
    print("[*] 正在生成 HTML 对比文件...")
    html_template = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>图片对比查看器</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background-color: #f7f7f7; color: #333; }}
        .header {{ background-color: #ffffff; padding: 12px 24px; border-bottom: 1px solid #e0e0e0; box-shadow: 0 1px 3px rgba(0,0,0,0.04); position: sticky; top: 0; z-index: 1000; }}
        .header h1 {{ margin: 0; font-size: 20px; }}
        .comparison-table {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
        .comparison-table th, .comparison-table td {{ padding: 12px; text-align: center; vertical-align: top; border-bottom: 1px solid #e0e0e0; }}
        .comparison-table th {{ background-color: #f2f2f2; font-weight: 600; position: sticky; top: 57px; z-index: 999; }}
        .comparison-table tr:nth-child(even) {{ background-color: #fafafa; }}
        .comparison-table tr:hover {{ background-color: #f0f5ff; }}
        .filename-cell {{ font-weight: 500; font-size: 14px; color: #555; word-break: break-all; text-align: left; padding-left: 20px; }}
        .image-card {{ background-color: #ffffff; border-radius: 6px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); overflow: hidden; margin: auto; max-width: 512px; }}
        .image-card a {{ display: block; background-color: #fcfcfc; }}
        .image-card img {{ display: block; width: 100%; height: auto; object-fit: contain; }}
        .placeholder {{ display: flex; align-items: center; justify-content: center; height: 200px; background-color: #f0f0f0; color: #999; font-size: 14px; border-radius: 6px; }}
    </style>
</head>
<body>
    <div class="header"><h1>图片对比</h1></div>
    <table class="comparison-table">
        <thead><tr><th style="width: 15%;">基准文件名 (来自第一列)</th>{table_headers}</tr></thead>
        <tbody>{table_rows}</tbody>
    </table>
</body>
</html>"""

    table_headers = "".join(f"<th>{html.escape(col['label'])}</th>" for col in columns)
    table_rows_html = []
    for row in image_rows:
        row_html = f'<tr><td class="filename-cell">{html.escape(row["filename"])}</td>'
        for col_data in row["columns"]:
            row_html += "<td>"
            if not col_data["missing"]:
                public_url = f"{base_url}/{col_data['url_path']}"
                row_html += f"""
                <div class="image-card">
                    <a href="{public_url}" target="_blank" title="点击查看原图">
                        <img src="{public_url}" alt="{html.escape(row['filename'])}" loading="lazy">
                    </a>
                </div>"""
            else:
                row_html += '<div class="placeholder">图片未找到</div>'
            row_html += "</td>"
        row_html += "</tr>"
        table_rows_html.append(row_html)
    final_html = html_template.format(table_headers=table_headers, table_rows="\n".join(table_rows_html))
    output_path = os.path.join(output_dir, output_filename)
    try:
        os.makedirs(output_dir, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(final_html)
        print(f"✅ 成功生成可视化文件: {output_path}")
    except IOError as e:
        print(f"❌ 写入文件时出错 {output_path}: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="一键生成多列图片对比的公开网页。", formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("-d", "--dir", action="append", dest="directories", required=True, metavar="LABEL:PATH", help="指定一个用于对比的目录。格式为 '列标题:目录路径'。\n可以多次使用此参数来添加多个对比列。\n例如: -d \"原图:/path/to/ref\" -d \"Ours:/path/to/our_results\"")
    parser.add_argument("-o", "--output-dir", required=True, help="用于存放生成的 index.html 和临时文件的输出目录。")
    parser.add_argument("-p", "--port", type=int, default=8000, help="本地 Web 服务器使用的端口 (默认: 8000)。")
    parser.add_argument("--match-on", choices=['filename', 'basename', 'numeric-key', 'sorted-order'], default='numeric-key', 
                    help="文件匹配模式:\n"
                            "'filename': 严格按完整文件名匹配（包括扩展名）。\n"
                            "'basename': 按文件名主体匹配（忽略扩展名差异）。\n"
                            "'numeric-key': (默认) 按文件名中的最后一个数字进行智能匹配。\n"
                            "'sorted-order': 按文件名排序后的顺序进行匹配。")
    parser.add_argument("--base-url", default=None, help="直接指定外部可访问的基础 URL（设置后不启动 ngrok），例如: https://xxxx.trycloudflare.com")
    args = parser.parse_args()

    columns = []
    for item in args.directories:
        try:
            label, path = item.split(":", 1)
            if not os.path.isdir(path):
                print(f"❌ 错误: 目录 '{path}' 不存在。"); sys.exit(1)
            columns.append({"label": label, "path": os.path.abspath(path)})
        except ValueError:
            print(f"❌ 错误: 无效的目录参数格式 '{item}'。请使用 '标题:路径' 的格式。"); sys.exit(1)

    temp_gallery_dir = os.path.join(os.path.abspath(args.output_dir), "temp_gallery_files")
    if os.path.exists(temp_gallery_dir): shutil.rmtree(temp_gallery_dir)
    os.makedirs(temp_gallery_dir); temp_dirs.append(temp_gallery_dir)

    print(f"[*] 正在使用 '{args.match_on}' 模式扫描和映射文件...")
    column_file_maps = [build_file_map(col['path'], args.match_on) for col in columns]

    print("[*] 正在匹配并准备图片文件...")
    reference_map = column_file_maps[0]
    sorted_keys = sorted(reference_map.keys())

    image_rows = []
    for key in sorted_keys:
        ref_filename = reference_map[key]
        row_data = {"filename": ref_filename, "columns": []}
        for i, col in enumerate(columns):
            current_map = column_file_maps[i]
            col_data = {"missing": True}
            if key in current_map:
                filename = current_map[key]
                source_path = os.path.join(col['path'], filename)
                # 使用数字索引作为安全的目录名，避免非ASCII字符问题
                safe_dir_name = str(i)
                dest_dir = os.path.join(temp_gallery_dir, safe_dir_name)
                os.makedirs(dest_dir, exist_ok=True)

                dest_path = os.path.join(dest_dir, filename)
                shutil.copy(source_path, dest_path)

                col_data["missing"] = False
                # URL路径也使用安全的数字索引目录
                col_data["url_path"] = f"{safe_dir_name}/{quote(filename)}"
            row_data["columns"].append(col_data)
        image_rows.append(row_data)
    print(f"✅ 找到 {len(sorted_keys)} 组图片进行对比。")

    start_http_server(temp_gallery_dir, args.port)
    public_url = args.base_url.rstrip("/") if args.base_url else start_ngrok(args.port)
    create_comparison_html(os.path.abspath(args.output_dir), public_url, columns, image_rows)

    print("\n" + "="*50)
    print("🚀 网页已准备就绪！🚀")
    print("请在浏览器中打开以下公开 URL 进行访问:")
    print(f"\n   {public_url}\n")
    print("="*50)
    print("(服务正在后台运行，按 Ctrl+C 即可关闭所有服务并退出)")

    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        sys.exit(0)

if __name__ == "__main__":
    main()