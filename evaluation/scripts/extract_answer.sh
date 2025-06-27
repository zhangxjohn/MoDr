# CUDA_VISIBLE_DEVICES='0,1,2,3' \
# python eval_vllm.py \
#     --model_name_or_path "Qwen/Qwen2.5-32B-Instruct" \
#     --data_name "math" \
#     --prompt_type "qwen-instruct" \
#     --temperature 0.0 \
#     --start_idx 0 \
#     --end_idx -1 \
#     --n_sampling 1 \
#     --k 1 \
#     --split "test" \
#     --max_tokens 32768 \
#     --seed 0 \
#     --top_p 1 \
#     --surround_with_messages \

cd /mnt/share2/home/zhangxj/workspace/AdpRecurrent

CUDA_VISIBLE_DEVICES='0' /home/cola/miniconda3/envs/cola/bin/python extract_answer.py \
    --model_name_or_path /home/zhangxj/llm_zoo/Qwen2.5-3B-Instruct \
    --data_name extract_answer \
    --prompt_type qwen-instruct \
    --split mawps \
    --temperature 0.6 \
    --start_idx 0 \
    --end_idx -1 \
    --max_tokens 16384 \
    --seed 42 \
    --top_p 0.95 \
    --surround_with_messages \

