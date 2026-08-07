import pymysql
import json


# =====================
# MySQL配置
# =====================

MYSQL_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "041223",
    "database": "car_sales",
    "charset": "utf8mb4"
}



# =====================
# 获取数据库Schema
# =====================

def get_schema():

    conn = pymysql.connect(**MYSQL_CONFIG)

    cursor = conn.cursor()


    schema = {
        "database": MYSQL_CONFIG["database"],
        "tables": {},
        "relationships": []
    }


    # =====================
    # 获取所有表
    # =====================

    cursor.execute("SHOW TABLES")

    tables = cursor.fetchall()



    for table in tables:

        table_name = table[0]

        print("读取表:", table_name)


        cursor.execute(
            f"DESC `{table_name}`"
        )


        columns = cursor.fetchall()


        column_list = []


        for column in columns:

            column_info = {

                "name": column[0],

                "type": column[1],

                "nullable": column[2],

                "key": column[3]

            }


            column_list.append(column_info)



        schema["tables"][table_name] = {

            "columns": column_list

        }



    # =====================
    # 获取外键关系
    # =====================


    foreign_key_sql = """

    SELECT

        TABLE_NAME,

        COLUMN_NAME,

        REFERENCED_TABLE_NAME,

        REFERENCED_COLUMN_NAME


    FROM

        information_schema.KEY_COLUMN_USAGE


    WHERE

        TABLE_SCHEMA=%s

    AND

        REFERENCED_TABLE_NAME IS NOT NULL

    """



    cursor.execute(
        foreign_key_sql,
        (MYSQL_CONFIG["database"],)
    )


    foreign_keys = cursor.fetchall()



    for fk in foreign_keys:


        table_name = fk[0]

        column_name = fk[1]

        ref_table = fk[2]

        ref_column = fk[3]


        relationship = {

            "from":
            f"{table_name}.{column_name}",


            "to":
            f"{ref_table}.{ref_column}",


            "type":
            "foreign_key"

        }


        schema["relationships"].append(
            relationship
        )



    cursor.close()

    conn.close()


    return schema





# =====================
# 保存JSON
# =====================

if __name__ == "__main__":


    schema = get_schema()



    with open(
        "schema.json",
        "w",
        encoding="utf-8"
    ) as f:


        json.dump(

            schema,

            f,

            ensure_ascii=False,

            indent=4

        )



    print("\nSchema生成完成!")
