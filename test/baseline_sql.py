import json
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


# ======================
# 模型路径
# ======================

model_path = r"D:\models\Qwen\Qwen2.5-1.5B-Instruct"



# ======================
# 加载模型
# ======================

tokenizer = AutoTokenizer.from_pretrained(
    model_path
)


model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    dtype=torch.float16
)



# ======================
# 读取数据库Schema
# ======================

with open(
    "../sql_main/schema.json",
    "r",
    encoding="utf-8"
) as f:

    schema=json.load(f)



schema_text=json.dumps(
    schema,
    ensure_ascii=False,
    indent=2
)



# ======================
# 用户问题
# ======================


question="""

查询销售金额最高的三个车型

只输出SQL，不要解释。

"""


prompt=f"""

你是一名专业的MySQL数据库专家，
擅长根据业务需求生成准确SQL。


# 数据库结构

{schema_text}



# 数据库关系说明

请严格按照以下关系连接表：

1.
品牌与车型关系：

brand.brand_id = model.brand_id

说明：
一个品牌包含多个车型。



2.
车型与库存车辆关系：

model.model_id = inventory_vehicle.model_id

说明：
一个车型对应多个库存车辆。



3.
库存车辆与销售订单关系：

inventory_vehicle.vin = sales_order.vin

说明：
销售订单通过车辆VIN关联具体车型。



4.
客户与销售订单关系：

customer.customer_id = sales_order.customer_id

说明：
一个客户可以产生多个销售订单。



5.
员工与销售订单关系：

employee.employee_id = sales_order.sales_consultant_id

说明：
销售订单由销售顾问负责。



# SQL生成规则

生成SQL时：

1. 不允许假设不存在的字段。

2. 如果查询涉及车型销售数据：

必须按照：

sales_order
    |
    vin
    |
inventory_vehicle
    |
    model

路径进行关联。


3. 如果查询涉及品牌车型：

必须按照：

brand
    |
    brand_id
    |
model

路径进行关联。



# 用户问题

{question}



要求：

1. 只输出SQL
2. 不要输出Markdown代码块
3. 不要解释SQL过程
4. SQL必须符合MySQL8语法

"""



messages=[

    {
        "role":"user",
        "content":prompt
    }

]



text=tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)



inputs=tokenizer(
    text,
    return_tensors="pt"
).to(model.device)



outputs=model.generate(
    **inputs,
    max_new_tokens=512,
    temperature=0.1
)



answer=tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)



print(answer)