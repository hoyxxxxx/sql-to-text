# ==========================
# 品牌-车型查询
# ==========================

BRAND_MODEL_TEMPLATE = {

    "questions": [

        "查询{brand}品牌有哪些车型",
        "查看{brand}旗下所有车辆型号",
        "列出{brand}品牌的车型"

    ],


    "sql": """

SELECT
    m.series_name

FROM model m

JOIN brand b

ON m.brand_id = b.brand_id

WHERE b.brand_name = '{brand}';

"""

}



# ==========================
# 库存查询
# ==========================


INVENTORY_TEMPLATE = {

    "questions":[

        "查询所有库存车辆",
        "查看当前库存车辆信息",
        "列出库存中的车辆"

    ],


    "sql": """

SELECT *

FROM inventory_vehicle;

"""

}



# ==========================
# 销售金额车型排名
# ==========================


SALES_MODEL_TEMPLATE = {


    "questions":[

        "查询销售金额最高的三个车型",
        "统计销量金额排名前三的车型",
        "查询销售额最高的车型"

    ],


    "sql": """

SELECT

    m.series_name,

    SUM(od.amount) AS sales_amount


FROM order_detail od


JOIN sales_order so

ON od.order_id = so.order_id


JOIN inventory_vehicle iv

ON so.vin = iv.vin


JOIN model m

ON iv.model_id = m.model_id


GROUP BY

    m.series_name


ORDER BY

    sales_amount DESC


LIMIT 3;

"""

}






# ==========================
# 客户订单查询
# ==========================


CUSTOMER_ORDER_TEMPLATE={


"questions":[

"查询客户购买记录",

"查看客户历史订单"

],


"sql":"""

SELECT

c.customer_name,

so.order_id,

so.total_amount


FROM customer c


JOIN sales_order so

ON c.customer_id=so.customer_id;

"""

}






ALL_TEMPLATES=[

    BRAND_MODEL_TEMPLATE,

    INVENTORY_TEMPLATE,

    SALES_MODEL_TEMPLATE,

    CUSTOMER_ORDER_TEMPLATE

]