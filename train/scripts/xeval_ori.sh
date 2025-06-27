cd /mnt/share2/home/zhangxj/workspace/AdpRecurrent

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_ori.py \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "gsm8k" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --surround_with_messages \

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_ori.py \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "minerva" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --surround_with_messages \

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_ori.py \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "multiarith" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --surround_with_messages \

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_ori.py \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "addsub" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --surround_with_messages \

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_ori.py \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "aqua" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --surround_with_messages \

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_ori.py \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "singleeq" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --surround_with_messages \

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_ori.py \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "svamp" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --surround_with_messages \

echo "--------------------------------"
echo "Ori asdiv_aug"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_ori.py \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "asdiv_aug" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --surround_with_messages \