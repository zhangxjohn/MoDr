cd /mnt/share2/home/zhangxj/workspace/dynamic_recurrent

echo "--------------------------------"
echo "Multi_router aqua"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_multi_router_solution_custom_lora_gsm8k_E4_B4_250623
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
echo "Normal aqua"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_normal_solution_custom_lora_gsm8k_E1_B4_250623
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
echo "Multi_router mawps"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_multi_router_solution_custom_lora_gsm8k_E4_B4_250623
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
    --surround_with_messages \

echo "--------------------------------"
echo "Normal mawps"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_normal_solution_custom_lora_gsm8k_E1_B4_250623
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
    --surround_with_messages \


echo "--------------------------------"
echo "Multi_router minerva"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_multi_router_solution_custom_lora_gsm8k_E4_B4_250623
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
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
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Normal minerva"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_normal_solution_custom_lora_gsm8k_E1_B4_250623
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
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
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Multi_router svamp"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_multi_router_solution_custom_lora_gsm8k_E4_B4_250623
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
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
    --num_choices 1 \
    --surround_with_messages \

echo "--------------------------------"
echo "Normal svamp"
echo "--------------------------------"
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_normal_solution_custom_lora_gsm8k_E1_B4_250623
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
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
    --num_choices 1 \
    --surround_with_messages \