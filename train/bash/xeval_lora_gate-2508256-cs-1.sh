# 采用170K数据集，训练了1个epoch的模型

cd /mnt/share2/home/zhangxj/workspace/AdpRecurrent


output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_commonsense_custom_lora_E4_B8_250820

echo "--------------------------------"
echo "Gate boolq"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_nl.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/170k_anl \
    --data_name "boolq" \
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

echo "--------------------------------"
echo "Gate piqa"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_nl.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/170k_anl \
    --data_name "piqa" \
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

echo "--------------------------------"
echo "Gate siqa"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_nl.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/170k_anl \
    --data_name "siqa" \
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

echo "--------------------------------"
echo "Gate hellaswag"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_nl.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/170k_anl \
    --data_name "hellaswag" \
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

# echo "--------------------------------"
# echo "Gate winogrande"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_nl.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs/170k_anl \
#     --data_name "winogrande" \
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

# echo "--------------------------------"
# echo "Gate ARC-Easy"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_nl.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs/170k_anl \
#     --data_name "ARC-Easy" \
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

# echo "--------------------------------"
# echo "Gate ARC-Challenge"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_nl.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs/170k_anl \
#     --data_name "ARC-Challenge" \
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

# echo "--------------------------------"
# echo "Gate openbookqa"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf_nl.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs/170k_anl \
#     --data_name "openbookqa" \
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