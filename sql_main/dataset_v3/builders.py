# -*- coding: utf-8 -*-
"""
查询意图生成器:根据 schema 元数据 + 数据库真实值,生成 QuerySpec 语义规格。

每个构建函数只负责"决定查询的语义"(选哪些表/列/条件/聚合/排序),
SQL 的最终拼装交给 engine.render。这里没有任何写死的 SQL 模板。
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from .engine import QuerySpec, SpecHint, WhereCond
from .model import Column, Schema, Table
from .grounding import Grounding


class SkipIntent(Exception):
    """当前组合缺少合适的列或真实值,由外层重试其它组合。"""


# ---------------------------------------------------------------
# 业务元数据:连接场景(起点表→终点表)、分组列、统计列
# 这些描述"业务含义",不包含 SQL 语句。
# ---------------------------------------------------------------

# (start, end): 有业务价值的连接路径
JOIN_SCENARIOS: List[Tuple[str, str]] = [
    ("brand", "model"),
    ("brand", "inventory_vehicle"),
    ("brand", "sales_order"),
    ("brand", "order_detail"),
    ("brand", "customer_intention"),
    ("model", "inventory_vehicle"),
    ("model", "sales_order"),
    ("model", "order_detail"),
    ("customer", "sales_order"),
    ("customer", "order_detail"),
    ("customer", "service_order"),
    ("customer", "customer_intention"),
    ("customer", "model"),
    ("customer", "brand"),
    ("employee", "sales_order"),
    ("employee", "model"),
    ("inventory_vehicle", "sales_order"),
    ("sales_order", "order_detail"),
    ("service_order", "service_detail"),
]

# 分组列: (分组表, 分组列, 中文标签)
GROUP_SPEC = {
    ("brand", "model"): ("brand", "brand_name", "品牌"),
    ("brand", "inventory_vehicle"): ("brand", "brand_name", "品牌"),
    ("brand", "sales_order"): ("brand", "brand_name", "品牌"),
    ("brand", "order_detail"): ("brand", "brand_name", "品牌"),
    ("brand", "customer_intention"): ("brand", "brand_name", "品牌"),
    ("model", "inventory_vehicle"): ("model", "series_name", "车系"),
    ("model", "sales_order"): ("model", "series_name", "车系"),
    ("model", "order_detail"): ("model", "series_name", "车系"),
    ("customer", "sales_order"): ("customer", "name", "客户"),
    ("customer", "order_detail"): ("customer", "name", "客户"),
    ("customer", "service_order"): ("customer", "name", "客户"),
    ("customer", "customer_intention"): ("customer", "name", "客户"),
    ("customer", "model"): ("customer", "name", "客户"),
    ("customer", "brand"): ("customer", "name", "客户"),
    ("employee", "sales_order"): ("employee", "name", "销售顾问"),
    ("employee", "model"): ("employee", "name", "销售顾问"),
    ("inventory_vehicle", "sales_order"): ("sales_order", "order_status", "订单状态"),
    ("sales_order", "order_detail"): ("order_detail", "detail_type", "明细类型"),
    ("service_order", "service_detail"): ("service_detail", "item_name", "服务项目"),
}

# 统计列(可加总/取均等的金额列),None 表示只统计数量
MEASURE = {
    ("brand", "model"): None,
    ("brand", "inventory_vehicle"): "inventory_vehicle.retail_price",
    ("brand", "sales_order"): None,
    ("brand", "order_detail"): "order_detail.amount",
    ("brand", "customer_intention"): None,
    ("model", "inventory_vehicle"): None,
    ("model", "sales_order"): None,
    ("model", "order_detail"): "order_detail.amount",
    ("customer", "sales_order"): "sales_order.total_amount",
    ("customer", "order_detail"): "order_detail.amount",
    ("customer", "service_order"): "service_order.total_cost",
    ("customer", "customer_intention"): None,
    ("customer", "model"): None,
    ("customer", "brand"): None,
    ("employee", "sales_order"): "sales_order.total_amount",
    ("employee", "model"): None,
    ("inventory_vehicle", "sales_order"): "sales_order.total_amount",
    ("sales_order", "order_detail"): "order_detail.amount",
    ("service_order", "service_detail"): "service_detail.amount",
}

# 统计列的中文业务名(问句中使用)
MEASURE_LABELS = {
    "inventory_vehicle.retail_price": "零售价",
    "inventory_vehicle.purchase_cost": "采购成本",
    "order_detail.amount": "销售金额",
    "sales_order.total_amount": "订单金额",
    "service_order.total_cost": "服务费用",
    "service_detail.amount": "项目金额",
}

# 每张表里适合做 WHERE 等值条件的"名称类"字段
NAME_COLS = {
    "brand": "brand_name",
    "model": "series_name",
    "customer": "name",
    "employee": "name",
    "inventory_vehicle": "vin",
}


# ---------------------------------------------------------------
# 工具
# ---------------------------------------------------------------

def _alias(schema: Schema, table: str) -> str:
    return schema.tables[table].alias


def _qualify(schema: Schema, qualified: str) -> str:
    """把 'table.col' 变成 '别名.col'。"""
    t, c = qualified.split(".", 1)
    return f"{_alias(schema, t)}.{c}"


def _fmt(v) -> str:
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


class SpecFactory:
    """负责生成查询语义规格。rng 用于可控的随机。"""

    def __init__(self, schema: Schema, grounding: Grounding, rng):
        self.schema = schema
        self.gnd = grounding
        self.rng = rng
        self.nonview = [t for t in schema.tables.values() if not t.is_view]
        self.views = [t for t in schema.tables.values() if t.is_view]

    # ---------- 基础选择 ----------

    def _pick(self, items):
        return items[self.rng.randrange(len(items))]

    def _pick_table(self, include_views: bool = True, exclude: Tuple[str, ...] = ()) -> Table:
        pool = [t for t in self.nonview + (self.views if include_views else [])
                if t.name not in exclude]
        return self._pick(pool)

    def _pick_cols(self, table: Table, n: int, prefer_plain: bool = True) -> List[Column]:
        """选 n 个非主键列作为查询列。"""
        cands = [c for c in table.columns if not c.is_primary]
        if not cands:
            cands = table.columns
        return self.rng.sample(cands, min(n, len(cands)))

    def _select_expr(self, table: Table, col: Column, multi: bool) -> str:
        if multi:
            return f"{_alias(self.schema, table.name)}.{col.name}"
        return col.name

    # ---------- 单表:SELECT ----------

    def build_select(self) -> Tuple[QuerySpec, SpecHint]:
        table = self._pick_table()
        multi = False
        cols = self._pick_cols(table, self.rng.randint(1, 3))
        selects = [self._select_expr(table, c, multi) for c in cols]
        spec = QuerySpec(
            select=selects,
            tables=[table.name],
            use_alias=False,
        )
        hint = SpecHint(
            intent="select",
            tables=[(table.name, table.label)],
            selects=[(e, c.label) for e, c in zip(selects, cols)],
        )
        return spec, hint

    def build_select_all(self) -> Tuple[QuerySpec, SpecHint]:
        table = self._pick_table()
        spec = QuerySpec(select=["*"], tables=[table.name], use_alias=False)
        hint = SpecHint(intent="select_all", tables=[(table.name, table.label)],
                        selects=[("*", "全部字段")])
        return spec, hint

    def build_count(self) -> Tuple[QuerySpec, SpecHint]:
        table = self._pick_table()
        spec = QuerySpec(select=["COUNT(*) AS cnt"], tables=[table.name], use_alias=False)
        hint = SpecHint(intent="count", tables=[(table.name, table.label)],
                        selects=[("COUNT(*)", "数量")])
        return spec, hint

    def build_distinct(self) -> Tuple[QuerySpec, SpecHint]:
        table = self._pick_table()
        cols = self._pick_cols(table, 1)
        col = cols[0]
        spec = QuerySpec(select=[col.name], tables=[table.name], distinct=True, use_alias=False)
        hint = SpecHint(intent="distinct", tables=[(table.name, table.label)],
                        selects=[(col.name, col.label)], distinct=True)
        return spec, hint

    # ---------- 单表:WHERE ----------

    def build_where(self) -> Tuple[QuerySpec, SpecHint]:
        table = self._pick_table(exclude=("safety_stock",))
        kind = self.rng.choice(["eq", "eq", "cmp", "between", "in", "like", "null", "and"])

        cols = []
        if kind == "eq":
            col = self._pick_nominal(table)
            if col is None:
                raise SkipIntent()
            value = self.gnd.pick(table.name, col.name, self.rng)
            if value is None:
                raise SkipIntent()
            conds = [WhereCond(self._select_expr(table, col, False), "=", value)]
            cols = [col]
            cond_texts = [(col.label, "=", col.value_label(value))]
        elif kind == "cmp":
            col = self._pick_numeric(table)
            if col is None:
                raise SkipIntent()
            rng_vals = self.gnd.col(table.name, col.name)
            v = self._numeric_value(rng_vals)
            op = self.rng.choice([">", ">=", "<", "<="])
            conds = [WhereCond(self._select_expr(table, col, False), op, v)]
            cols = [col]
            cond_texts = [(col.label, op, col.value_label(v))]
        elif kind == "between":
            col = self._pick_rangeable(table)
            if col is None:
                raise SkipIntent()
            g = self.gnd.col(table.name, col.name)
            if g is None or not g.values:
                raise SkipIntent()
            vals = sorted(g.values[:8])
            if len(vals) < 2:
                raise SkipIntent()
            lo, hi = self.rng.choice(vals), self.rng.choice(vals)
            if lo == hi:
                raise SkipIntent()
            if lo > hi:
                lo, hi = hi, lo
            conds = [WhereCond(self._select_expr(table, col, False), "BETWEEN", (lo, hi))]
            cols = [col]
            cond_texts = [(col.label, "BETWEEN", f"{col.value_label(lo)}和{col.value_label(hi)}")]
        elif kind == "in":
            col = self._pick_nominal(table)
            if col is None:
                raise SkipIntent()
            g = self.gnd.col(table.name, col.name)
            cands = (g.values if g else []) or col.enum_values
            cands = [c for c in cands if c is not None]
            if len(cands) < 2:
                raise SkipIntent()
            vals = self.rng.sample(cands, min(3, len(cands)))
            conds = [WhereCond(self._select_expr(table, col, False), "IN", list(vals))]
            cols = [col]
            cond_texts = [(col.label, "IN", "或".join(col.value_label(v) for v in vals))]
        elif kind == "like":
            col = self._pick_text(table)
            if col is None:
                raise SkipIntent()
            g = self.gnd.col(table.name, col.name)
            real = [v for v in (g.values if g else []) if v]
            if not real:
                raise SkipIntent()
            v = self._pick(real)
            chunk = self._like_chunk(v)
            conds = [WhereCond(self._select_expr(table, col, False), "LIKE", chunk)]
            cols = [col]
            cond_texts = [(col.label, "LIKE", f"'{chunk}'")]
        elif kind == "null":
            nullable = [c for c in table.columns if c.nullable]
            if not nullable:
                raise SkipIntent()
            col = self._pick(nullable)
            op = self.rng.choice(["IS NULL", "IS NOT NULL"])
            conds = [WhereCond(self._select_expr(table, col, False), op, None)]
            cols = [col]
            cond_texts = [(col.label, op, "")]
        else:  # "and": 两个条件组合
            col1 = self._pick_nominal(table)
            if col1 is None:
                raise SkipIntent()
            v1 = self.gnd.pick(table.name, col1.name, self.rng)
            if v1 is None:
                raise SkipIntent()
            c1 = WhereCond(self._select_expr(table, col1, False), "=", v1)
            t1 = (col1.label, "=", col1.value_label(v1))
            # 第二个条件:数值比较或枚举
            numeric = self._pick_numeric(table)
            c2 = None
            t2 = None
            if numeric and numeric.name != col1.name:
                g = self.gnd.col(table.name, numeric.name)
                v2 = self._numeric_value(g)
                c2 = WhereCond(self._select_expr(table, numeric, False), self.rng.choice([">", "<="]), v2)
                t2 = (numeric.label, c2.op, numeric.value_label(v2))
            else:
                other = [c for c in table.nominal_cols if c.name != col1.name]
                if other:
                    c2c = self._pick(other)
                    v2 = self.gnd.pick(table.name, c2c.name, self.rng)
                    if v2 is not None:
                        c2 = WhereCond(self._select_expr(table, c2c, False), "=", v2)
                        t2 = (c2c.label, "=", c2c.value_label(v2))
            if c2 is None:
                raise SkipIntent()
            conds = [c1, c2]
            cols = [col1]
            cond_texts = [t1, t2]

        # SELECT * 或选部分列
        if self.rng.random() < 0.5 or kind in ("null",):
            selects = ["*"]
            sel_hint = [("*", "全部字段")]
        else:
            n = self.rng.randint(1, 2)
            extra = self._pick_cols(table, n, prefer_plain=True)
            selects = [self._select_expr(table, c, False) for c in extra]
            sel_hint = [(e, c.label) for e, c in zip(selects, extra)]

        spec = QuerySpec(select=selects, tables=[table.name], where=conds, use_alias=False)
        hint = SpecHint(intent="where", tables=[(table.name, table.label)],
                        selects=sel_hint, where=cond_texts)
        return spec, hint

    # ---------- 单表:聚合 ----------

    def _group_by_cols(self, table: Table) -> List[Column]:
        """适合 GROUP BY 的低基数列。"""
        prefer = ["status", "model_type", "department", "role", "order_status",
                  "detail_type", "service_type", "intention_level", "gender", "year"]
        out = [c for c in table.columns if c.name in prefer]
        if not out:
            out = table.nominal_cols
        return out

    def _agg_expr(self, table: Table, kind: str) -> Tuple[str, str]:
        """返回 (SQL表达式, 中文标签)。kind: count/sum/avg/max/min"""
        if kind == "count":
            return "COUNT(*)", "数量"
        num = self._pick_numeric(table)
        if num is None:
            return "COUNT(*)", "数量"
        col_q = self._select_expr(table, num, False)
        label = num.label
        if kind == "sum":
            return f"SUM({col_q}) AS total", f"{label}合计"
        if kind == "avg":
            return f"AVG({col_q}) AS avg_val", f"平均{label}"
        if kind == "max":
            return f"MAX({col_q}) AS max_val", f"最高{label}"
        if kind == "min":
            return f"MIN({col_q}) AS min_val", f"最低{label}"
        return "COUNT(*)", "数量"

    def build_agg_group(self) -> Tuple[QuerySpec, SpecHint]:
        table = self._pick_table(exclude=("safety_stock", "brand"))
        groups = self._group_by_cols(table)
        if not groups:
            raise SkipIntent()
        gcol = self._pick(groups)
        kind = self.rng.choice(["count", "count", "sum", "avg", "max", "min"])
        agg_expr, agg_label = self._agg_expr(table, kind)
        g_expr = self._select_expr(table, gcol, False)

        spec = QuerySpec(
            select=[f"{g_expr} AS grp", agg_expr],
            tables=[table.name],
            group_by=[g_expr],
            use_alias=False,
        )
        hint = SpecHint(
            intent="agg_group",
            tables=[(table.name, table.label)],
            selects=[(g_expr, gcol.label), (agg_expr, agg_label)],
            group_cols=[(g_expr, gcol.label)],
        )
        return spec, hint

    def build_agg_having(self) -> Tuple[QuerySpec, SpecHint]:
        table = self._pick_table(exclude=("safety_stock", "brand"))
        groups = self._group_by_cols(table)
        if not groups:
            raise SkipIntent()
        gcol = self._pick(groups)
        g_expr = self._select_expr(table, gcol, False)

        use_sum = self.rng.random() < 0.4
        if use_sum:
            num = self._pick_numeric(table)
            if num is None:
                use_sum = False
        if use_sum:
            col_q = self._select_expr(table, num, False)
            agg_expr = f"SUM({col_q})"
            agg_label = f"{num.label}合计"
            g = self.gnd.col(table.name, num.name)
            hi = g.num_max if g and g.num_max else 50
            threshold = round(hi * self.rng.uniform(0.2, 0.6), 2)
            cond = f"{agg_expr} > {_fmt(threshold)}"
            cond_label = f"{agg_label}大于{_fmt(threshold)}万" if num.unit else f"{agg_label}大于{_fmt(threshold)}"
        else:
            agg_expr = "COUNT(*)"
            agg_label = "数量"
            threshold = self.rng.randint(2, 4)
            cond = f"{agg_expr} > {threshold}"
            cond_label = f"{agg_label}大于{threshold}"

        spec = QuerySpec(
            select=[f"{g_expr} AS grp", agg_expr],
            tables=[table.name],
            group_by=[g_expr],
            having=[cond],
            use_alias=False,
        )
        hint = SpecHint(
            intent="agg_having",
            tables=[(table.name, table.label)],
            selects=[(g_expr, gcol.label), (agg_expr, agg_label)],
            group_cols=[(g_expr, gcol.label)],
            having=[cond_label],
        )
        return spec, hint

    def build_topk(self) -> Tuple[QuerySpec, SpecHint]:
        table = self._pick_table(exclude=("safety_stock", "brand"))
        groups = self._group_by_cols(table)
        if not groups:
            raise SkipIntent()
        gcol = self._pick(groups)
        g_expr = self._select_expr(table, gcol, False)

        kind = self.rng.choice(["count", "count", "sum", "max", "min"])
        if kind == "count":
            agg_expr = "COUNT(*) AS cnt"
            agg_label = "数量"
        else:
            num = self._pick_numeric(table)
            if num is None:
                agg_expr, agg_label = "COUNT(*) AS cnt", "数量"
            else:
                col_q = self._select_expr(table, num, False)
                if kind == "sum":
                    agg_expr = f"SUM({col_q}) AS total"
                    agg_label = f"{num.label}合计"
                elif kind == "max":
                    agg_expr = f"MAX({col_q}) AS max_val"
                    agg_label = f"最高{num.label}"
                else:
                    agg_expr = f"MIN({col_q}) AS min_val"
                    agg_label = f"最低{num.label}"

        order_expr = agg_expr.split(" AS ")[0]
        k = self.rng.randint(2, 5)
        direction = "DESC" if kind != "min" else "ASC"
        spec = QuerySpec(
            select=[f"{g_expr} AS grp", agg_expr],
            tables=[table.name],
            group_by=[g_expr],
            order_by=[f"{order_expr} {direction}"],
            limit=k,
            use_alias=False,
        )
        hint = SpecHint(
            intent="topk",
            tables=[(table.name, table.label)],
            selects=[(g_expr, gcol.label), (agg_expr, agg_label)],
            group_cols=[(g_expr, gcol.label)],
            order=[(order_expr, agg_label, direction.lower())],
            limit=k,
        )
        return spec, hint

    # ---------- JOIN ----------

    def _join_tables(self, scenario: Tuple[str, str]) -> Optional[Tuple[str, str, List]]:
        """按场景生成有序连接路径。返回 (start, end, oriented_edges) 或 None。"""
        start, end = scenario
        edges = self.schema.ordered_path(start, end)
        if edges is None:
            return None
        return start, end, edges

    def _ordered_tables(self, edges: List) -> List[str]:
        tables = [edges[0].t1]
        for e in edges:
            tables.append(e.t2)
        return tables

    def build_join(self) -> Tuple[QuerySpec, SpecHint]:
        """JOIN 家族:select / where / agg_group / topk / count。"""
        scenario = self._pick(JOIN_SCENARIOS)
        res = self._join_tables(scenario)
        if res is None:
            raise SkipIntent()
        start, end, edges = res
        tables = self._ordered_tables(edges)
        sub = self.rng.choice(["select", "select", "where", "where", "agg", "topk", "count"])
        if sub == "select":
            return self._join_select(start, end, tables, edges)
        if sub == "where":
            return self._join_where(start, end, tables, edges)
        if sub == "agg":
            return self._join_agg(start, end, tables, edges)
        if sub == "topk":
            return self._join_topk(start, end, tables, edges)
        return self._join_count(start, end, tables, edges)

    def _join_select(self, start, end, tables, edges) -> Tuple[QuerySpec, SpecHint]:
        s, e = self.schema.tables[start], self.schema.tables[end]
        # 选择:起点名称列 + 终点 1-2 个列
        s_name = NAME_COLS.get(start)
        sel_exprs = []
        sel_hints = []
        if s_name and s.col(s_name):
            c = s.col(s_name)
            sel_exprs.append(f"{_alias(self.schema, start)}.{c.name}")
            sel_hints.append((sel_exprs[-1], c.label))
        end_cols = self._pick_cols(e, self.rng.randint(1, 2))
        for c in end_cols:
            expr = f"{_alias(self.schema, end)}.{c.name}"
            sel_exprs.append(expr)
            sel_hints.append((expr, c.label))

        spec = QuerySpec(select=sel_exprs, tables=tables,
                         joins=[(x.t1, x.c1, x.t2, x.c2) for x in edges], use_alias=True)
        hint = SpecHint(intent="join_select",
                        tables=[(t, self.schema.tables[t].label) for t in tables],
                        selects=sel_hints)
        return spec, hint

    def _join_where(self, start, end, tables, edges) -> Tuple[QuerySpec, SpecHint]:
        s_t = self.schema.tables[start]
        e_t = self.schema.tables[end]
        # WHERE 列:优先取起点表的名称列,否则枚举列
        cond_col = None
        s_name = NAME_COLS.get(start)
        if s_name and s_t.col(s_name):
            cond_col = s_t.col(s_name)
        if cond_col is None:
            cand = self._pick_nominal(s_t)
            cond_col = cand
        if cond_col is None:
            raise SkipIntent()

        value = self.gnd.pick(start, cond_col.name, self.rng)
        if value is None:
            raise SkipIntent()

        cond = WhereCond(f"{_alias(self.schema, start)}.{cond_col.name}", "=", value)
        # SELECT:终点表若干列(或 *)
        if self.rng.random() < 0.5:
            sel_exprs = ["*"]
            sel_hints = [("*", "全部字段")]
        else:
            sel_exprs, sel_hints = [], []
            for c in self._pick_cols(e_t, self.rng.randint(1, 2)):
                expr = f"{_alias(self.schema, end)}.{c.name}"
                sel_exprs.append(expr)
                sel_hints.append((expr, c.label))

        spec = QuerySpec(select=sel_exprs, tables=tables,
                         joins=[(x.t1, x.c1, x.t2, x.c2) for x in edges],
                         where=[cond], use_alias=True)
        hint = SpecHint(intent="join_where",
                        tables=[(t, self.schema.tables[t].label) for t in tables],
                        selects=sel_hints,
                        where=[(cond_col.label, "=", cond_col.value_label(value))])
        return spec, hint

    def _join_agg(self, start, end, tables, edges) -> Tuple[QuerySpec, SpecHint]:
        g_t, g_c, g_label = GROUP_SPEC[(start, end)]
        if g_t not in tables:
            raise SkipIntent()  # 分组表必须出现在连接路径中
        measure = MEASURE.get((start, end))

        use_sum = measure is not None and self.rng.random() < 0.6
        if use_sum:
            mq = _qualify(self.schema, measure)
            agg_expr = f"SUM({mq}) AS total"
            agg_label = MEASURE_LABELS.get(measure, "金额合计")
        else:
            agg_expr = "COUNT(*) AS cnt"
            agg_label = "数量"

        gq = f"{_alias(self.schema, g_t)}.{g_c}"
        spec = QuerySpec(select=[f"{gq} AS grp", agg_expr], tables=tables,
                         joins=[(x.t1, x.c1, x.t2, x.c2) for x in edges],
                         group_by=[gq], use_alias=True)
        hint = SpecHint(intent="join_agg_group",
                        tables=[(t, self.schema.tables[t].label) for t in tables],
                        selects=[(gq, g_label), (agg_expr, agg_label)],
                        group_cols=[(gq, g_label)])
        return spec, hint

    def _join_topk(self, start, end, tables, edges) -> Tuple[QuerySpec, SpecHint]:
        g_t, g_c, g_label = GROUP_SPEC[(start, end)]
        if g_t not in tables:
            raise SkipIntent()  # 分组表必须出现在连接路径中
        measure = MEASURE.get((start, end))

        if measure is not None and self.rng.random() < 0.7:
            mq = _qualify(self.schema, measure)
            agg_expr = f"SUM({mq}) AS total"
            agg_label = MEASURE_LABELS.get(measure, "金额合计")
            direction = "DESC"
        else:
            agg_expr = "COUNT(*) AS cnt"
            agg_label = "数量"
            direction = "DESC"

        gq = f"{_alias(self.schema, g_t)}.{g_c}"
        order_expr = agg_expr.split(" AS ")[0]
        k = self.rng.randint(2, 5)
        spec = QuerySpec(select=[f"{gq} AS grp", agg_expr], tables=tables,
                         joins=[(x.t1, x.c1, x.t2, x.c2) for x in edges],
                         group_by=[gq], order_by=[f"{order_expr} {direction}"],
                         limit=k, use_alias=True)
        hint = SpecHint(intent="join_topk",
                        tables=[(t, self.schema.tables[t].label) for t in tables],
                        selects=[(gq, g_label), (agg_expr, agg_label)],
                        group_cols=[(gq, g_label)],
                        order=[(order_expr, agg_label, direction.lower())],
                        limit=k)
        return spec, hint

    def _join_count(self, start, end, tables, edges) -> Tuple[QuerySpec, SpecHint]:
        s_t = self.schema.tables[start]
        cond_col = None
        s_name = NAME_COLS.get(start)
        if s_name and s_t.col(s_name):
            cond_col = s_t.col(s_name)
        if cond_col is None:
            cond_col = self._pick_nominal(s_t)
        if cond_col is None:
            raise SkipIntent()
        value = self.gnd.pick(start, cond_col.name, self.rng)
        if value is None:
            raise SkipIntent()

        cond = WhereCond(f"{_alias(self.schema, start)}.{cond_col.name}", "=", value)
        spec = QuerySpec(select=["COUNT(*) AS cnt"], tables=tables,
                         joins=[(x.t1, x.c1, x.t2, x.c2) for x in edges],
                         where=[cond], use_alias=True)
        hint = SpecHint(intent="join_count",
                        tables=[(t, self.schema.tables[t].label) for t in tables],
                        selects=[("COUNT(*)", "数量")],
                        where=[(cond_col.label, "=", cond_col.value_label(value))])
        return spec, hint

    # ---------- 视图 ----------

    def build_view(self) -> Tuple[QuerySpec, SpecHint]:
        view = self._pick(self.views)
        name = view.name
        sub = self.rng.choice(["select", "select_all", "where", "topk"])

        if sub == "select_all":
            spec = QuerySpec(select=["*"], tables=[name], use_alias=False)
            return spec, SpecHint(intent="view_select", tables=[(name, view.label)],
                                  selects=[("*", "全部字段")])
        if sub == "select":
            cols = self._pick_cols(view, self.rng.randint(1, 3))
            exprs = [c.name for c in cols]
            spec = QuerySpec(select=exprs, tables=[name], use_alias=False)
            return spec, SpecHint(intent="view_select", tables=[(name, view.label)],
                                  selects=[(e, c.label) for e, c in zip(exprs, cols)])
        if sub == "where":
            return self._view_where(view)
        return self._view_topk(view)

    def _view_where(self, view: Table) -> Tuple[QuerySpec, SpecHint]:
        # 等值条件列优先:客户等级/性别/品牌/服务状态
        eq_col = None
        for cand in ("客户等级", "性别", "品牌", "状态", "服务类型", "车系"):
            if view.col(cand):
                eq_col = view.col(cand)
                break
        # 数值比较列
        num_col = self._pick_numeric(view)
        use_eq = eq_col is not None and self.rng.random() < 0.6
        if use_eq:
            g = self.gnd.col(view.name, eq_col.name)
            v = self.gnd.pick(view.name, eq_col.name, self.rng)
            if v is None:
                v = self._pick(eq_col.enum_values) if eq_col.enum_values else None
            if v is None:
                raise SkipIntent()
            cond = WhereCond(eq_col.name, "=", v)
            cond_hint = (eq_col.label, "=", eq_col.value_label(v))
        elif num_col is not None:
            g = self.gnd.col(view.name, num_col.name)
            hi = g.num_max if g and g.num_max else 10
            op = self.rng.choice([">", ">=", "<"])
            v = round(hi * self.rng.uniform(0.3, 0.9), 2)
            cond = WhereCond(num_col.name, op, v)
            cond_hint = (num_col.label, op, num_col.value_label(v))
        else:
            raise SkipIntent()

        if self.rng.random() < 0.5:
            selects, sel_hints = ["*"], [("*", "全部字段")]
        else:
            cols = self._pick_cols(view, self.rng.randint(1, 2))
            selects = [c.name for c in cols]
            sel_hints = [(c.name, c.label) for c in cols]

        spec = QuerySpec(select=selects, tables=[view.name], where=[cond], use_alias=False)
        hint = SpecHint(intent="view_where", tables=[(view.name, view.label)],
                        selects=sel_hints, where=[cond_hint])
        return spec, hint

    def _view_topk(self, view: Table) -> Tuple[QuerySpec, SpecHint]:
        # 排序列
        order_col = None
        for cand in ("购车总额", "销售额", "总库存", "在库数量", "订单数", "毛利", "已售数量"):
            if view.col(cand):
                order_col = view.col(cand)
                break
        if order_col is None:
            raise SkipIntent()
        # 分组列(展示实体)
        group_col = None
        for cand in ("客户姓名", "销售顾问", "品牌", "车系"):
            if view.col(cand):
                group_col = view.col(cand)
                break
        if group_col is None:
            group_col = order_col

        k = self.rng.randint(2, 5)
        order_expr = order_col.name
        spec = QuerySpec(select=[f"{group_col.name} AS grp", order_col.name],
                         tables=[view.name], order_by=[f"{order_expr} DESC"], limit=k,
                         use_alias=False)
        hint = SpecHint(intent="view_topk", tables=[(view.name, view.label)],
                        selects=[(group_col.name, group_col.label), (order_col.name, order_col.label)],
                        order=[(order_expr, order_col.label, "desc")], limit=k)
        return spec, hint

    # ---------- 列选择辅助 ----------

    def _pick_nominal(self, table: Table) -> Optional[Column]:
        pool = table.nominal_cols
        if not pool:
            return None
        return self._pick(pool)

    @staticmethod
    def _is_id_like(name: str) -> bool:
        """标识类字段(编号/VIN/外键),不适合做数值聚合。"""
        return name.endswith("_id") or name in ("vin", "employee_no", "phone",
                                                "customer_id", "model_id")

    def _pick_numeric(self, table: Table) -> Optional[Column]:
        pool = [c for c in table.numeric_cols if not self._is_id_like(c.name)]
        if not pool:
            return None
        return self._pick(pool)

    def _pick_rangeable(self, table: Table) -> Optional[Column]:
        """可用于 BETWEEN 的数值或日期列。"""
        pool = [c for c in table.columns if (c.is_numeric or c.is_date)
                and not self._is_id_like(c.name)]
        if not pool:
            return None
        return self._pick(pool)

    def _pick_text(self, table: Table) -> Optional[Column]:
        pool = [c for c in table.columns if c.is_text and c.name in
                ("name", "address", "description", "config_name", "series_name",
                 "item_name", "employee_no", "phone", "remark", "displacement")]
        if not pool:
            return None
        return self._pick(pool)

    def _numeric_value(self, g) -> Optional[float]:
        """从数值范围内取一个有意义的比较值。"""
        if g is None or g.num_min is None or g.num_max is None:
            return None
        hi = g.num_max
        lo = g.num_min
        if self.rng.random() < 0.5:
            return round(hi * self.rng.uniform(0.4, 0.95), 2)
        return round(lo + (hi - lo) * self.rng.uniform(0.2, 0.8), 2)

    @staticmethod
    def _like_chunk(value) -> str:
        s = str(value).strip()
        if len(s) <= 2:
            return s
        maxlen = min(4, len(s))
        # 尽量从中间取一段,避免首尾字符
        if len(s) > maxlen:
            start = max(1, (len(s) - maxlen) // 2)
            if start + maxlen > len(s):
                start = len(s) - maxlen
        else:
            start = 0
        return s[start:start + maxlen]
