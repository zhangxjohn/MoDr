# Adaptive Recurrent LLM

![Architecture](figures/Architecture.png)

## Math Reasoning
| Method | GSM8K | MAWPS | AQuA | MultiArith | AddSub | SingleEq |
|--------|-------|-------|------|------------|--------|----------|
| Dataset Size | 1319 | 238 | 254 | 600 | 395 | 508 |
| Answer Type | Number | Number | Option | Number | Number | Number |
| ori (r=16) | 43.59 | 71.85 | 27.95 | 79.83 | 71.90 | 76.97 |
| ori_sft (r=16)  | 49.43 | 78.15 | 30.71 | 87.17 | 74.68 | 80.31 |
| **ours** (r=16)  | **50.27** | **79.41** | **33.86** | **90.17** | **76.20** | **80.51** |
- Date: 2025-06-27