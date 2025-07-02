cd /mnt/share2/home/zhangxj/workspace/AdpRecurrent


output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_random_solution_custom_lora_gsm8k_E4_B4_250630

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python train/scripts/sft.py \
    --model_path /mnt/share2/llm_zoo/huginn-0125 \
    --dataset_path /mnt/share2/home/zhangxj/workspace/datasets/train_math_gsm8k_aqua_mawps_10k_20250612.json \
    --output_dir $output_dir \
    --custom_bos_token "<|begin_header|>Huginn<|end_header|>" \
    --label_type solution \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 4 \
    --max_seq_len 512 \
    --max_samples 10000 \
    --learning_rate 4e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --label_names labels \
    --router_type random \
    --use_peft lora \
    --num_choices 1 \
    --num_branches 4 \
    --num_steps 16,4 \
    --mean_recurrence 32 \
    --mean_backprop_depth 8 \
    --topk_method noaux_tc \
    --scoring_func sigmoid \
    --aux_loss_alpha 0.000 \
    --update_rate 0.001 \
    --remove_unused_columns False \
    --save_steps 500 \
    --save_total_limit 1 \
    --do_eval False \
    --eval_strategy no \
    --eval_steps 100 \
    --log-level info \
    --logging_strategy steps \
    --logging_steps 1 \
    --seed 42 \
    --is_debug False \
    --run_name $output_dir \
    --report_to "none" \
    --max_grad_norm 0.2 \
    --weight_decay 1e-4 \


echo "--------------------------------"
echo "Random gsm8k"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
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
    --num_choices 1 \
    --surround_with_messages \

# echo "--------------------------------"
# echo "Random multiarith"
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
#     --top_p 1 \
#     --seed 0 \
#     --num_steps 16 \
#     --num_choices 1 \
#     --surround_with_messages \

# echo "--------------------------------"
# echo "Random addsub"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
#     --data_name "addsub" \
#     --temperature 0.0001 \
#     --start_idx 0 \
#     --end_idx -1 \
#     --split "test" \
#     --max_tokens 1024 \
#     --top_p 1 \
#     --seed 0 \
#     --num_steps 16 \
#     --num_choices 1 \
#     --surround_with_messages \

# echo "--------------------------------"
# echo "Random singleeq"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
#     --data_name "singleeq" \
#     --temperature 0.0001 \
#     --start_idx 0 \
#     --end_idx -1 \
#     --split "test" \
#     --max_tokens 1024 \
#     --top_p 1 \
#     --seed 0 \
#     --num_steps 16 \
#     --num_choices 1 \
#     --surround_with_messages \

# echo "--------------------------------"
# echo "Random aqua"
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
#     --top_p 1 \
#     --seed 0 \
#     --num_steps 16 \
#     --num_choices 1 \
#     --surround_with_messages \

# echo "--------------------------------"
# echo "Random mawps"
# echo "--------------------------------"
# CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
#     --model_name_or_path $output_dir/final \
#     --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
#     --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
#     --data_name "mawps" \
#     --temperature 0.0001 \
#     --start_idx 0 \
#     --end_idx -1 \
#     --split "test" \
#     --max_tokens 1024 \
#     --top_p 1 \
#     --seed 0 \
#     --num_steps 16 \
#     --num_choices 1 \
#     --surround_with_messages \


echo "--------------------------------"
echo "Gate singleeq"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_solution_custom_lora_gsm8k_E4_B4_250627
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "singleeq" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 1 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate aqua"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_solution_custom_lora_gsm8k_E4_B4_250627
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "aqua" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 1 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate singleeq"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_solution_custom_lora_gsm8k_E4_B4_250627
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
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
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate aqua"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_solution_custom_lora_gsm8k_E4_B4_250627
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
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
    --num_choices 1 \
    --surround_with_messages \


echo "--------------------------------"
echo "Gate gsm8k"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_solution_custom_lora_gsm8k_E4_B4_250627
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "gsm8k" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 1 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \



echo "--------------------------------"
echo "Random multiarith"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_random_solution_custom_lora_gsm8k_E4_B4_250630
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "multiarith" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 1 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Random addsub"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_random_solution_custom_lora_gsm8k_E4_B4_250630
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
    --top_p 1 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Random singleeq"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_random_solution_custom_lora_gsm8k_E4_B4_250630
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "singleeq" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 1 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Random aqua"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_random_solution_custom_lora_gsm8k_E4_B4_250630
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "aqua" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 1 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Random mawps"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_random_solution_custom_lora_gsm8k_E4_B4_250630
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs \
    --data_name "mawps" \
    --temperature 0.0001 \
    --start_idx 0 \
    --end_idx -1 \
    --split "test" \
    --max_tokens 1024 \
    --top_p 1 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --surround_with_messages \