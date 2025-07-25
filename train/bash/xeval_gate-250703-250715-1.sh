cd /mnt/share2/home/zhangxj/workspace/AdpRecurrent

output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_solution_custom_lora_gsm8k_E4_B4_250703

# Gate-random
# echo "--------------------------------"
# echo "Gate-random aqua"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
#     --data_name "aqua" \
#     --temperature 0.0001 \
#     --start_idx 0 \
#     --end_idx -1 \
#     --split "test" \
#     --max_tokens 1024 \
#     --top_p 0.95 \
#     --seed 0 \
#     --num_steps 16 \
#     --num_choices 1 \
#     --router_choice_idx "random" \
#     --surround_with_messages \


# echo "--------------------------------"
# echo "Gate-2 multiarith"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
#     --data_name "multiarith" \
#     --temperature 0.0001 \
#     --start_idx 0 \
#     --end_idx -1 \
#     --split "test" \
#     --max_tokens 1024 \
#     --top_p 0.95 \
#     --seed 0 \
#     --num_steps 16 \
#     --num_choices 1 \
#     --router_choice_idx "2" \
#     --surround_with_messages \


# echo "--------------------------------"
# echo "Gate multiarith"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
#     --data_name "multiarith" \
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


echo "--------------------------------"
echo "Gate-2 addsub"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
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
    --num_choices 1 \
    --router_choice_idx "2" \
    --surround_with_messages \