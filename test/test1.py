from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


model_path = r"D:\models\Qwen\Qwen2.5-1.5B-Instruct"


print("正在加载Tokenizer...")


tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True
)


print("正在加载模型...")


model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True
)


print("模型加载完成")


messages = [
    {
        "role":"user",
        "content":"你好，请介绍一下自己"
    }
]


text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)


inputs = tokenizer(
    text,
    return_tensors="pt"
).to(model.device)


outputs = model.generate(
    **inputs,
    max_new_tokens=200
)


response = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)


print(response)