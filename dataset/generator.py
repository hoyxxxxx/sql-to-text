import json
import random
import pymysql

from templates import ALL_TEMPLATES



# ==========================
# MySQL配置
# ==========================

MYSQL_CONFIG = {

    "host":"localhost",
    "port":3306,
    "user":"root",
    "password":"041223",
    "database":"car_sales",
    "charset":"utf8mb4"

}



# ==========================
# 读取Schema
# ==========================

def load_schema():


    with open(
        "../sql_main/schema.json",
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)




# ==========================
# Schema转文本
# ==========================

def schema_to_text(schema):


    text="数据库结构:\n\n"


    for table,info in schema["tables"].items():


        text += table+"(\n"


        for col in info["columns"]:

            text += "    "+col["name"]+"\n"


        text += ")\n\n"


    return text





# ==========================
# 查询数据库实体
# ==========================

def query_database(sql):


    conn=pymysql.connect(
        **MYSQL_CONFIG
    )


    cursor=conn.cursor()


    cursor.execute(sql)


    result=cursor.fetchall()


    cursor.close()

    conn.close()



    return [
        x[0]
        for x in result
    ]





# ==========================
# 获取品牌
# ==========================

def get_brands():


    return query_database(

        """
        SELECT brand_name
        FROM brand;
        """

    )





# ==========================
# 生成训练数据
# ==========================

def generate():


    schema=load_schema()


    schema_text=schema_to_text(schema)



    brands=get_brands()



    dataset=[]



    for template in ALL_TEMPLATES:


        for question in template["questions"]:


            q=question


            sql=template["sql"]



            # 替换品牌

            if "{brand}" in q:


                brand=random.choice(
                    brands
                )


                q=q.replace(
                    "{brand}",
                    brand
                )


                sql=sql.replace(
                    "{brand}",
                    brand
                )




            item={


                "instruction":
                "根据数据库结构生成SQL",



                "input":

                schema_text
                +
                "\n用户问题:\n"
                +
                q,



                "output":

                sql.strip()

            }



            dataset.append(item)




    return dataset





# ==========================
# main
# ==========================

if __name__=="__main__":


    data=generate()



    random.shuffle(data)



    with open(

        "train.json",

        "w",

        encoding="utf-8"

    ) as f:


        json.dump(

            data,

            f,

            ensure_ascii=False,

            indent=4

        )



    print(
        "训练数据生成完成"
    )


    print(
        "数量:",
        len(data)
    )