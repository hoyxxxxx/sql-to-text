import json
import random


# ==========================
# 读取Schema
# ==========================

def load_schema():

    with open(
        "schema.json",
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)



# ==========================
# 生成单表查询
# ==========================

def generate_single_table(schema):

    dataset = []


    for table_name, table in schema["tables"].items():

        columns = table["columns"]


        # 取普通字段

        for column in columns:


            col = column["name"]



            # 查询全部字段

            question = (
                f"查询{table_name}表中的{col}信息"
            )


            sql = f"""
                SELECT
                        {col}
                FROM
                {table_name};
                """.strip()



            dataset.append({

                "instruction":
                "根据数据库结构生成SQL",


                "input":
                question,


                "output":
                sql

            })



    return dataset

# ==========================
# 生成COUNT统计
# ==========================

def generate_count(schema):

    dataset=[]


    for table_name in schema["tables"]:


        question = (
            f"查询{table_name}表的数据数量"
        )


        sql=f"""
SELECT
    COUNT(*)
FROM
    {table_name};
""".strip()



        dataset.append({

            "instruction":
            "根据数据库结构生成SQL",


            "input":
            question,


            "output":
            sql

        })


    return dataset





# ==========================
# 生成条件查询
# ==========================

def generate_where(schema):

    dataset=[]


    examples=[

        ("查询宝马品牌信息",
         """
SELECT *
FROM brand
WHERE brand_name='宝马';
"""),


        ("查询库存状态为已售的车辆",
         """
SELECT *
FROM inventory_vehicle
WHERE status='已售';
"""),


    ]



    for q,s in examples:


        dataset.append({

            "instruction":
            "根据数据库结构生成SQL",


            "input":
            q,


            "output":
            s.strip()

        })


    return dataset





# ==========================
# 生成JOIN数据
# ==========================

def generate_join(schema):

    dataset=[]



    relationships=schema.get(
        "relationships",
        []
    )



    for r in relationships:


        left=r["from"].split(".")
        right=r["to"].split(".")



        table1=left[0]

        col1=left[1]


        table2=right[0]

        col2=right[1]



        question=(

            f"查询{table1}和{table2}关联信息"

        )


        sql=f"""
SELECT *
FROM {table1}
JOIN {table2}
ON {table1}.{col1}={table2}.{col2};
""".strip()



        dataset.append({

            "instruction":
            "根据数据库结构生成SQL",


            "input":
            question,


            "output":
            sql

        })


    return dataset





# ==========================
# 主函数
# ==========================

if __name__=="__main__":


    schema=load_schema()



    dataset=[]



    print("生成单表查询...")
    dataset.extend(
        generate_single_table(schema)
    )



    print("生成统计查询...")
    dataset.extend(
        generate_count(schema)
    )



    print("生成条件查询...")
    dataset.extend(
        generate_where(schema)
    )



    print("生成JOIN查询...")
    dataset.extend(
        generate_join(schema)
    )



    # 打乱

    random.shuffle(dataset)



    with open(
        "train.json",
        "w",
        encoding="utf-8"
    ) as f:


        json.dump(

            dataset,

            f,

            ensure_ascii=False,

            indent=4

        )



    print(
        "数据生成完成!"
    )


    print(
        "数量:",
        len(dataset)
    )