#!/usr/bin/env python3

import yaml
from transformers import HfArgumentParser
from train.debug.sft import TrainingArguments, ModelArgs

def test_yaml_parsing():
    """测试YAML配置文件解析"""
    try:
        # 解析YAML文件
        parser = HfArgumentParser([TrainingArguments, ModelArgs])
        training_args, model_args = parser.parse_yaml_file("/mnt/share2/home/zhangxj/workspace/AdpRecurrent/train/debug/train_lora_gate.yaml")
        
        print("✅ YAML解析成功!")
        print(f"学习率类型: {type(training_args.learning_rate)}, 值: {training_args.learning_rate}")
        print(f"权重衰减类型: {type(training_args.weight_decay)}, 值: {training_args.weight_decay}")
        print(f"模型路径: {model_args.model_path}")
        print(f"数据集路径: {model_args.dataset_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ YAML解析失败: {e}")
        return False

if __name__ == "__main__":
    test_yaml_parsing() 