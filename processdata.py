# create_multiset_metadata_jsonl.py
import os, json, glob

DATASETS = [
    "/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/nano0_processed_1",
    "/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/nano1_processed_1",
    "/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/nano2_processed_1",
    "/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/nano3_processed_1",
    # "/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/nano4_processed-1",
    "/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/nanoonline_processed-new",
    "/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/nano_150k_1w",
]
OUTPUT_JSONL = "/mnt/data/0/datasets/iwc_ssd/shensheng/code/data_maker/data/combined_metadata.jsonl"

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif")

def ensure(p): return os.path.abspath(p)

def collect_refs(root, fname, max_ref_folders=8):
    # 支持 reference、reference1、reference2、reference3...
    cand_dirs = ["reference"] + [f"reference{i}" for i in range(1, max_ref_folders+1)]
    paths = []
    for d in cand_dirs:
        p = os.path.join(root, d, fname)
        if os.path.exists(p):
            paths.append(ensure(p))
    return paths

def read_caption(root, fname_wo_ext):
    cap = os.path.join(root, "captions", f"{fname_wo_ext}.txt")
    if os.path.exists(cap):
        with open(cap, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""

def main():
    n = 0
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as out:
        for root in DATASETS:
            end_dir = os.path.join(root, "end")
            if not os.path.isdir(end_dir):
                print(f"跳过：未找到 {end_dir}")
                continue
            for path in sorted(glob.glob(os.path.join(end_dir, "*"))):
                if not path.lower().endswith(IMG_EXTS): 
                    continue
                fname = os.path.basename(path)
                fname_wo_ext = os.path.splitext(fname)[0]

                image_abs = ensure(path)
                refs = collect_refs(root, fname)
                if not refs:
                    # 没有参考图就跳过该样本
                    continue

                prompt = read_caption(root, fname_wo_ext)

                item = {
                    "image": image_abs,
                    "kontext_images": refs,   # 多图，列表即可
                    "prompt": prompt
                }
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
                n += 1
    print(f"写入 {n} 条样本 -> {OUTPUT_JSONL}")

if __name__ == "__main__":
    main()