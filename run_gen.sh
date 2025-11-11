# 1) 先开隧道，拿到公网 URL（例如 Cloudflare Tunnel 指向本地 8001）
cloudflared tunnel --url http://127.0.0.1:8001
# python3 gen_html.py \
#   -d "Input:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/online_cases_processed/reference1" \
#   -d "Ours:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/real_data_processed/flux_online_cases_Normal-v1-128-epoch-3-ref1.5-wbg" \
#   -d "Ours2:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/real_data_processed/flux_online_cases_Normal-v1-128-epoch-3-ref3-wobg" \
#   -d "FLuxkontext_ori:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/online_cases_processed/fluxori_online_cases_ref3-wobg" \
#   -d "nanobanan:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/online_cases_processed/end" \
#   -o /mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/comparison_results/online_cases_processed


python3 gen_html.py \
  -p 8001 \
  -d "Input:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/real_data_processed/office_suit/reference1" \
  -d "Ours:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/real_data_processed/flux_office_suit_Normal-v1-128-epoch-3-ref3.0" \
  -d "FLuxkontext_ori:/mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/results/real_data_processed/fluxori_office_suit" \
  -d "nanobanana:/mnt/data/0/datasets/iwc_ssd/shensheng/code/benchmark/datasets/real_data_processed/office_suit/end" \
  -o /mnt/data/0/datasets/iwc_ssd/shensheng/project_dev/DiffSynth-Studio/comparison_results/real_data_processed/office_suit
  