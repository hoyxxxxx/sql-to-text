# -*- coding: utf-8 -*-
"""
Schema 数据模型:把 schema.json 解析成可编程的元数据。

提供:
  - 表 / 列的中文业务标签(用于自然语言问句)
  - 字段类型的归一化(数值 / 日期 / 文本 / 枚举)
  - 外键关系图与连接路径搜索(BFS)

注意:本模块不包含任何硬编码 SQL,只负责描述数据库结构。
"""
from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ==========================
# 中文业务标签(元数据,非SQL)
# ==========================

TABLE_LABELS: Dict[str, str] = {
    "brand": "品牌",
    "model": "车型",
    "customer": "客户",
    "employee": "员工",
    "inventory_vehicle": "库存车辆",
    "sales_order": "销售订单",
    "order_detail": "订单明细",
    "service_order": "服务订单",
    "service_detail": "服务明细",
    "customer_intention": "客户购车意向",
    "safety_stock": "安全库存",
    "v_customer_value": "客户价值",
    "v_inventory_summary": "库存汇总",
    "v_sales_performance": "销售业绩",
}

TABLE_ALIASES: Dict[str, str] = {
    "brand": "b",
    "model": "m",
    "customer": "cu",
    "employee": "e",
    "inventory_vehicle": "iv",
    "sales_order": "so",
    "order_detail": "od",
    "service_order": "sv",
    "service_detail": "sd",
    "customer_intention": "ci",
    "safety_stock": "ss",
    "v_customer_value": "vcv",
    "v_inventory_summary": "vis",
    "v_sales_performance": "vsp",
}

# 列中文标签。单位统一为"万元",标注在 unit 中,不写进 label。
COLUMN_LABELS: Dict[Tuple[str, str], str] = {
    ("brand", "brand_id"): "品牌编号",
    ("brand", "brand_name"): "品牌名称",
    ("model", "model_id"): "车型编号",
    ("model", "brand_id"): "所属品牌",
    ("model", "series_name"): "车系名称",
    ("model", "year"): "年款",
    ("model", "config_name"): "配置名称",
    ("model", "guide_price"): "指导价",
    ("model", "displacement"): "排量",
    ("model", "model_type"): "车型类型",
    ("customer", "customer_id"): "客户编号",
    ("customer", "name"): "客户姓名",
    ("customer", "gender"): "性别",
    ("customer", "phone"): "手机号",
    ("customer", "id_card"): "身份证号",
    ("customer", "address"): "地址",
    ("customer", "first_visit_date"): "首次到店日期",
    ("employee", "employee_id"): "员工编号",
    ("employee", "name"): "员工姓名",
    ("employee", "employee_no"): "工号",
    ("employee", "role"): "岗位角色",
    ("employee", "department"): "所属部门",
    ("employee", "hire_date"): "入职日期",
    ("employee", "supervisor_id"): "直属上级编号",
    ("inventory_vehicle", "vin"): "车辆VIN码",
    ("inventory_vehicle", "model_id"): "车型编号",
    ("inventory_vehicle", "color"): "车身颜色",
    ("inventory_vehicle", "production_date"): "生产日期",
    ("inventory_vehicle", "warehouse_date"): "入库日期",
    ("inventory_vehicle", "purchase_cost"): "采购成本",
    ("inventory_vehicle", "retail_price"): "零售价",
    ("inventory_vehicle", "status"): "库存状态",
    ("sales_order", "order_id"): "订单编号",
    ("sales_order", "customer_id"): "客户编号",
    ("sales_order", "sales_consultant_id"): "销售顾问编号",
    ("sales_order", "vin"): "车辆VIN码",
    ("sales_order", "total_amount"): "订单总金额",
    ("sales_order", "deposit_amount"): "定金",
    ("sales_order", "order_status"): "订单状态",
    ("sales_order", "created_at"): "下单时间",
    ("sales_order", "delivery_time"): "交车时间",
    ("order_detail", "detail_id"): "明细编号",
    ("order_detail", "order_id"): "订单编号",
    ("order_detail", "detail_type"): "明细类型",
    ("order_detail", "description"): "明细描述",
    ("order_detail", "amount"): "明细金额",
    ("service_order", "service_id"): "服务单编号",
    ("service_order", "customer_id"): "客户编号",
    ("service_order", "vin"): "车辆VIN码",
    ("service_order", "service_type"): "服务类型",
    ("service_order", "service_consultant_id"): "服务顾问编号",
    ("service_order", "created_at"): "服务创建时间",
    ("service_order", "expected_completion_time"): "预计完成时间",
    ("service_order", "total_cost"): "服务总费用",
    ("service_order", "status"): "服务状态",
    ("service_detail", "detail_id"): "服务明细编号",
    ("service_detail", "service_id"): "服务单编号",
    ("service_detail", "item_name"): "服务项目名称",
    ("service_detail", "quantity"): "项目数量",
    ("service_detail", "unit_price"): "项目单价",
    ("service_detail", "amount"): "项目金额",
    ("customer_intention", "intention_id"): "意向编号",
    ("customer_intention", "customer_id"): "客户编号",
    ("customer_intention", "model_id"): "意向车型编号",
    ("customer_intention", "intention_level"): "意向等级",
    ("customer_intention", "remark"): "意向备注",
    ("customer_intention", "follow_consultant"): "跟进顾问编号",
    ("customer_intention", "next_contact_date"): "下次联系日期",
    ("safety_stock", "model_id"): "车型编号",
    ("safety_stock", "threshold"): "安全库存阈值",
}

# 视图列本身已是中文,直接作为标签
VIEW_COLUMN_LABELS: Dict[Tuple[str, str], str] = {
    ("v_customer_value", "customer_id"): "客户编号",
    ("v_inventory_summary", "model_id"): "车型编号",
    ("v_sales_performance", "employee_id"): "员工编号",
}

# 金额单位(万元)字段
MONETARY_COLUMNS = {
    ("model", "guide_price"),
    ("inventory_vehicle", "purchase_cost"),
    ("inventory_vehicle", "retail_price"),
    ("sales_order", "total_amount"),
    ("sales_order", "deposit_amount"),
    ("order_detail", "amount"),
    ("service_order", "total_cost"),
    ("service_detail", "unit_price"),
    ("service_detail", "amount"),
    ("v_customer_value", "购车总额"),
    ("v_customer_value", "服务总费用"),
    ("v_inventory_summary", "指导价"),
    ("v_sales_performance", "销售额"),
    ("v_sales_performance", "毛利"),
    ("v_sales_performance", "平均单价"),
}

NUMERIC_TYPES = {"int", "bigint", "decimal", "float", "double", "smallint", "tinyint"}
DATE_TYPES = {"date", "datetime", "timestamp"}

# 适合做等值/IN 条件的文本列(业务名词)
_COND_TEXT_COLS = {
    "brand_name", "series_name", "config_name", "name", "item_name",
    "service_type", "detail_type", "order_status", "status", "color",
    "displacement", "intention_level", "model_type", "role", "department",
    "gender", "employee_no", "year",
}

# 外键中需要忽略的自引用关系(员工上级)
_SKIP_FK = {("employee", "supervisor_id")}


@dataclass
class Column:
    name: str
    type: str                 # MySQL 原始类型,如 varchar(50) / enum('在库','已售出')
    nullable: bool
    key: str                  # PRI / UNI / MUL / ""
    label: str                # 中文业务标签
    unit: str = ""            # "万" 或 ""
    col_type: str = "text"    # numeric / date / enum / text
    enum_values: List[str] = field(default_factory=list)

    @property
    def is_enum(self) -> bool:
        return self.col_type == "enum"

    @property
    def is_numeric(self) -> bool:
        return self.col_type == "numeric"

    @property
    def is_date(self) -> bool:
        return self.col_type == "date"

    @property
    def is_text(self) -> bool:
        return self.col_type == "text"

    @property
    def is_primary(self) -> bool:
        return self.key == "PRI"

    def value_label(self, value) -> str:
        """把真实值转成问句里使用的形式,如 30 -> '30万', '在库' -> \"'在库'\"。"""
        if value is None:
            return ""
        if isinstance(value, str):
            return f"'{value}'"
        if isinstance(value, (int, float)):
            num = _fmt_num(value)
            return f"{num}{self.unit}" if self.unit else num
        # datetime/date
        if hasattr(value, "strftime"):
            return f"'{value.strftime('%Y-%m-%d')}'"
        return str(value)


def _fmt_num(value) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v == int(v):
        return str(int(v))
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s


def _normalize_type(raw: str) -> str:
    """把 MySQL 类型归一化为 numeric / date / enum / text。"""
    t = raw.lower().split("(")[0].strip()
    if t in NUMERIC_TYPES:
        return "numeric"
    if t in DATE_TYPES:
        return "date"
    if raw.lower().startswith("enum"):
        return "enum"
    return "text"


def _extract_enum_values(raw: str) -> List[str]:
    if not raw.lower().startswith("enum"):
        return []
    inner = raw[raw.index("(") + 1: raw.rindex(")")]
    vals = []
    for token in inner.split(","):
        token = token.strip().strip("'").strip('"')
        if token:
            vals.append(token)
    return vals


@dataclass
class Table:
    name: str
    label: str
    alias: str
    columns: List[Column] = field(default_factory=list)

    @property
    def is_view(self) -> bool:
        return self.name.startswith("v_")

    def col(self, name: str) -> Optional[Column]:
        for c in self.columns:
            if c.name == name:
                return c
        return None

    def cols(self, *names: str) -> List[Column]:
        out = []
        for n in names:
            c = self.col(n)
            if c:
                out.append(c)
        return out

    @property
    def nominal_cols(self) -> List[Column]:
        """低基数字段(枚举、名称类文本等),适合等值/IN 条件。"""
        out = []
        for c in self.columns:
            if c.is_enum or (c.is_text and c.name in _COND_TEXT_COLS):
                out.append(c)
        return out

    @property
    def numeric_cols(self) -> List[Column]:
        return [c for c in self.columns if c.is_numeric]

    @property
    def date_cols(self) -> List[Column]:
        return [c for c in self.columns if c.is_date]


@dataclass
class Relationship:
    from_table: str
    from_col: str
    to_table: str
    to_col: str

    @property
    def key(self) -> Tuple[str, str]:
        return (self.from_table, self.from_col)


@dataclass
class Edge:
    """无向边:连接 t1 与 t2,条件为 t1.c1 = t2.c2。"""
    t1: str
    c1: str
    t2: str
    c2: str

    def pair(self):
        return frozenset({self.t1, self.t2})

    def col_in(self, t: str) -> str:
        return self.c1 if t == self.t1 else self.c2


class Schema:
    def __init__(self, tables: Dict[str, Table], relationships: List[Relationship]):
        self.tables = tables
        self.relationships = relationships
        self._edges: Dict[frozenset, Edge] = {}
        for r in relationships:
            if (r.from_table, r.from_col) in _SKIP_FK:
                continue
            e = Edge(r.from_table, r.from_col, r.to_table, r.to_col)
            self._edges[e.pair()] = e
        self._adj: Dict[str, List[Tuple[str, Edge]]] = {}
        for e in self._edges.values():
            self._adj.setdefault(e.t1, []).append((e.t2, e))
            self._adj.setdefault(e.t2, []).append((e.t1, e))

    def table(self, name: str) -> Optional[Table]:
        return self.tables.get(name)

    def edge_between(self, a: str, b: str) -> Optional[Edge]:
        return self._edges.get(frozenset({a, b}))

    def neighbors(self, t: str) -> List[Tuple[str, Edge]]:
        return self._adj.get(t, [])

    def path_between(self, start: str, end: str) -> Optional[List[Edge]]:
        """BFS 找最短连接路径(边序列)。start==end 时返回空路径。"""
        if start == end:
            return []
        visited = {start}
        q = deque([(start, [])])
        while q:
            cur, path = q.popleft()
            for nxt, edge in self.neighbors(cur):
                if nxt in visited:
                    continue
                new_path = path + [edge]
                if nxt == end:
                    return new_path
                visited.add(nxt)
                q.append((nxt, new_path))
        return None

    def ordered_path(self, start: str, end: str) -> Optional[List[Edge]]:
        """返回按 start→end 顺序排列好的边序列,每条边的 (t1,c1) 来自更靠近 start 的表。"""
        edges = self.path_between(start, end)
        if edges is None:
            return None
        return self._orient(edges, start)

    def _orient(self, edges: List[Edge], start: str) -> List[Edge]:
        # 先建立无向连接,再按 start 出发的方向把每条边定向为 (前置表,列,后置表,列)
        if not edges:
            return []
        oriented: List[Edge] = []
        prev = start
        for e in edges:
            other = e.t2 if e.t1 == prev else e.t1
            if e.t1 == prev:
                oriented.append(Edge(prev, e.c1, other, e.c2))
            else:
                oriented.append(Edge(prev, e.c2, other, e.c1))
            prev = other
        return oriented

    # ---------- 输入文本(供模型上下文) ----------

    def to_text(self) -> str:
        """生成带中文标签、类型、外键与枚举值的数据库结构说明。"""
        lines = []
        lines.append("数据库是汽车销售管理系统,数据库名 car_sales。金额单位统一为万元。")
        lines.append("")
        for i, name in enumerate(self.tables, 1):
            t = self.tables[name]
            lines.append(f"{i}. {name}({t.label})")
            for c in t.columns:
                base = f"   - {c.name}: {c.type}, {c.label}"
                if c.key == "PRI":
                    base += ", 主键"
                elif c.key == "UNI":
                    base += ", 唯一"
                if c.is_enum:
                    base += ", 枚举值: " + "/".join(c.enum_values)
                lines.append(base)
            lines.append("")
        lines.append("表关系(外键):")
        for j, r in enumerate(self.relationships, 1):
            lines.append(f"{j}. {r.from_table}.{r.from_col} → {r.to_table}.{r.to_col}")
        lines.append("")
        return "\n".join(lines)


def load_schema(path: Optional[str] = None) -> Schema:
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "schema.json")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    tables: Dict[str, Table] = {}
    for tname, info in raw["tables"].items():
        cols = []
        for c in info["columns"]:
            label = VIEW_COLUMN_LABELS.get((tname, c["name"]))
            if label is None:
                label = COLUMN_LABELS.get((tname, c["name"]), c["name"])
            unit = "万" if (tname, c["name"]) in MONETARY_COLUMNS else ""
            col_type = _normalize_type(c["type"])
            enum_vals = _extract_enum_values(c["type"]) if col_type == "enum" else []
            cols.append(Column(
                name=c["name"],
                type=c["type"],
                nullable=(c.get("nullable", "YES") == "YES"),
                key=c.get("key", ""),
                label=label,
                unit=unit,
                col_type=col_type,
                enum_values=enum_vals,
            ))
        tables[tname] = Table(
            name=tname,
            label=TABLE_LABELS.get(tname, tname),
            alias=TABLE_ALIASES.get(tname, tname[:2]),
            columns=cols,
        )

    rels = []
    for r in raw.get("relationships", []):
        ft, fc = r["from"].split(".")
        tt, tc = r["to"].split(".")
        rels.append(Relationship(ft, fc, tt, tc))

    return Schema(tables, rels)
