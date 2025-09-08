cd /mnt/share2/home/zhangxj/workspace/AdpRecurrent

### Commonsense

### Normal CoT commonsense 8k
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_normal_commonsense_cot_E1_B4_250822

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python train/scripts/sft.py \
    --model_path /mnt/share2/llm_zoo/huginn-0125 \
    --dataset_path /mnt/share2/home/zhangxj/workspace/AdpRecurrent/datasets/commonsense_qa_train_8k_20250822.json \
    --output_dir $output_dir \
    --custom_bos_token "<|begin_header|>Huginn<|end_header|>" \
    --label_type solution \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 1 \
    --max_seq_len 512 \
    --max_samples 10000 \
    --learning_rate 4e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --label_names labels \
    --router_type normal \
    --use_peft lora \
    --num_choices 1 \
    --num_branches 1 \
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
echo "Normal CoT commonsense 8k"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/anl \
    --data_name "commonsense" \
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

### Gate CoT commonsense 8k
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_gate_commonsense_cot_E4_B4_250822

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python train/scripts/sft.py \
    --model_path /mnt/share2/llm_zoo/huginn-0125 \
    --dataset_path /mnt/share2/home/zhangxj/workspace/AdpRecurrent/datasets/commonsense_qa_train_8k_20250822.json \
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
    --router_type gate \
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
echo "Gate CoT commonsense 8k"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/anl \
    --data_name "commonsense" \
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

## Strategy

### Normal CoT strategy 2k
output_dir=/mnt/share2/home/zhangxj/runs/zhangxj_recurrent_normal_strategy_cot_E1_B4_250822

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python train/scripts/sft.py \
    --model_path /mnt/share2/llm_zoo/huginn-0125 \
    --dataset_path /mnt/share2/home/zhangxj/workspace/AdpRecurrent/datasets/strategy_qa_train_2k_20250822.json \
    --output_dir $output_dir \
    --custom_bos_token "<|begin_header|>Huginn<|end_header|>" \
    --label_type solution \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 1 \
    --max_seq_len 512 \
    --max_samples 10000 \
    --learning_rate 4e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --label_names labels \
    --router_type normal \
    --use_peft lora \
    --num_choices 1 \
    --num_branches 1 \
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
echo "Normal CoT strategy 2k"
echo "--------------------------------"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python evaluation/eval_hf.py \
    --model_name_or_path $output_dir/final \
    --origin_model_path /mnt/share2/llm_zoo/huginn-0125 \
    --output_dir /mnt/share2/home/zhangxj/workspace/outputs/anl \
    --data_name "commonsense" \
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

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python train/scripts/sft.py \
    --model_path /mnt/share2/llm_zoo/huginn-0125 \
    --dataset_path /mnt/share2/home/zhangxj/workspace/AdpRecurrent/datasets/strategy_qa_train_2k_20250822.json \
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
    --router_type gate \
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

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python train/scripts/sft.py \
    --model_path /mnt/share2/llm_zoo/huginn-0125 \
    --dataset_path /mnt/share2/home/zhangxj/workspace/AdpRecurrent/datasets/truthful_qa_train_632_20250822.json \
    --output_dir $output_dir \
    --custom_bos_token "<|begin_header|>Huginn<|end_header|>" \
    --label_type solution \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --num_train_epochs 1 \
    --max_seq_len 512 \
    --max_samples 10000 \
    --learning_rate 4e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --label_names labels \
    --router_type normal \
    --use_peft lora \
    --num_choices 1 \
    --num_branches 1 \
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

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /home/cola/miniconda3/envs/cola/bin/python train/scripts/sft.py \
    --model_path /mnt/share2/llm_zoo/huginn-0125 \
    --dataset_path /mnt/share2/home/zhangxj/workspace/AdpRecurrent/datasets/truthful_qa_train_632_20250822.json \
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
    --router_type gate \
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