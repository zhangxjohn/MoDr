cd /mnt/share2/home/zhangxj/workspace/AdpRecurrent

### Commonsense

# ### Normal CoT commonsense 8k
# output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_normal_commonsense_cot_E1_B4_250822

# echo "--------------------------------"
# echo "Normal CoT commonsense 8k"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs/anl \
#     --data_name "commonsense" \
#     --temperature 0.0001 \
#     --start_idx 0 \
#     --end_idx -1 \
#     --split "test" \
#     --max_tokens 1024 \
#     --top_p 0.95 \
#     --seed 0 \
#     --num_steps 16 \
#     --num_choices 1 \
#     --surround_with_messages \

# ### Gate CoT commonsense 8k
# output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_commonsense_cot_E4_B4_250822

# echo "--------------------------------"
# echo "Gate CoT commonsense 8k"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs/anl \
#     --data_name "commonsense" \
#     --temperature 0.0001 \
#     --start_idx 0 \
#     --end_idx -1 \
#     --split "test" \
#     --max_tokens 1024 \
#     --top_p 0.95 \
#     --seed 0 \
#     --num_steps 16 \
#     --num_choices 1 \
#     --surround_with_messages \

## Strategy

### Normal CoT strategy 2k
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_normal_strategy_cot_E1_B4_250822

echo "--------------------------------"
echo "Normal CoT strategy 2k"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/anl \
    --data_name "strategy" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \

### Gate CoT strategy 2k
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_strategy_cot_E4_B4_250822

echo "--------------------------------"
echo "Gate CoT strategy 2k"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/anl \
    --data_name "strategy" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \

## Truthful

### Normal CoT truthful 2k
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_normal_truthful_cot_E1_B4_250822

echo "--------------------------------"
echo "Normal CoT truthful 2k"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/anl \
    --data_name "truthful" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \

### Gate CoT truthful 2k
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_truthful_cot_E4_B4_250822

echo "--------------------------------"
echo "Gate CoT truthful 2k"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/anl \
    --data_name "truthful" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \