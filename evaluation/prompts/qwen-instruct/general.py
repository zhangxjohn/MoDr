

system_prompt = "Please reason step by step, and put your final answer within \\boxed{}."

few_shot_prompt = ""

question_format = """{question}"""

system_nl_with_input_prompt = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. "

system_nl_without_input_prompt = "Below is an instruction that describes a task. Write a response that appropriately completes the request. "

question_format_with_input = """### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:"""

question_format_without_input = """### Instruction:\n{instruction}\n\n### Response:"""