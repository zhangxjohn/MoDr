cd /mnt/share2/home/zhangxj/workspace/AdpRecurrent

output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_solution_custom_lora_gsm8k_E4_B4_250703

# Gate-0
echo "Gate-0 gsm8k"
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
    --router_choice_idx "0" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-0 mawps"
echo "--------------------------------"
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
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --router_choice_idx "0" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-0 aqua"
echo "--------------------------------"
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
    --router_choice_idx "0" \
    --surround_with_messages \


echo "--------------------------------"
echo "Gate-0 multiarith"
echo "--------------------------------"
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
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --router_choice_idx "0" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-0 addsub"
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
    --router_choice_idx "0" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-0 singleeq"
echo "--------------------------------"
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
    --router_choice_idx "0" \
    --surround_with_messages \


# Gate-1
echo "--------------------------------"
echo "Gate-1 gsm8k"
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
    --router_choice_idx "1" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-1 mawps"
echo "--------------------------------"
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
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --router_choice_idx "1" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-1 aqua"
echo "--------------------------------"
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
    --router_choice_idx "1" \
    --surround_with_messages \


echo "--------------------------------"
echo "Gate-1 multiarith"
echo "--------------------------------"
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
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --router_choice_idx "1" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-1 addsub"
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
    --router_choice_idx "1" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-1 singleeq"
echo "--------------------------------"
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
    --router_choice_idx "1" \
    --surround_with_messages \


echo "--------------------------------"
echo "Gate-3 multiarith"
echo "--------------------------------"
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
    --top_p 0.95 \
    --seed 0 \
    --num_steps 16 \
    --num_choices 1 \
    --router_choice_idx "3" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-3 addsub"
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
    --router_choice_idx "3" \
    --surround_with_messages \

echo "--------------------------------"
echo "Gate-3 singleeq"
echo "--------------------------------"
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
    --router_choice_idx "3" \
    --surround_with_messages \