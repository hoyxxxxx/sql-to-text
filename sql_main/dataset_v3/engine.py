# -*- coding: utf-8 -*-
"""
SQL 语义规格(QuerySpec)与渲染器。

QuerySpec 是"查询的抽象描述",渲染器按规格把子句组装成 MySQL8 的 SQL。
规格由 builders 根据 schema 与真实数据生成,因此任何 SQL 都不是硬编码的,
而是"表 / 列 / 条件 / 聚合 / 排序"的组合。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .model import Schema


@dataclass
class WhereCond:
    column: str       # 限定列,如 "m.brand_id" 或单表下的 "status"
    op: str           # = != > >= < <= BETWEEN IN LIKE IS NULL IS NOT NULL
    value: object     # BETWEEN -> (lo,hi); IN -> list; 其余为标量

    def to_sql(self) -> str:
        col = self.column
        if self.op in ("IS NULL", "IS NOT NULL"):
            return f"{col} {self.op}"
        if self.op == "BETWEEN":
            lo, hi = self.value
            return f"{col} BETWEEN {_lit(lo)} AND {_lit(hi)}"
        if self.op == "IN":
            items = ", ".join(_lit(v) for v in self.value)
            return f"{col} IN ({items})"
        if self.op == "LIKE":
            return f"{col} LIKE '%{_lit_raw(self.value)}%'"
        return f"{col} {self.op} {_lit(self.value)}"


def _lit(v) -> str:
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    if hasattr(v, "strftime"):
        import datetime as _dt
        if isinstance(v, _dt.datetime):
            return "'" + v.strftime("%Y-%m-%d %H:%M:%S") + "'"
        return "'" + v.strftime("%Y-%m-%d") + "'"
    if v is None:
        return "NULL"
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


def _lit_raw(v) -> str:
    """LIKE 的原始值(不含引号),避免出现转义问题。"""
    return str(v).replace("'", "''")


@dataclass
class SpecHint:
    """面向自然语言问句的语义提示,与 QuerySpec 一一对应。"""
    intent: str                                 # select/select_all/count/distinct/where/agg_group/agg_having/topk/join_*/view_*
    tables: List[Tuple[str, str]] = field(default_factory=list)          # [(表名, 中文标签)]
    selects: List[Tuple[str, str]] = field(default_factory=list)         # [(SQL表达式, 中文标签)]
    where: List[Tuple[str, str, str]] = field(default_factory=list)      # [(列标签, 操作符, 值标签)]
    group_cols: List[Tuple[str, str]] = field(default_factory=list)      # [(表达式, 中文标签)]
    having: List[str] = field(default_factory=list)                      # 中文描述,如 "数量大于2"
    order: List[Tuple[str, str, str]] = field(default_factory=list)      # [(表达式, 中文标签, asc/desc)]
    limit: Optional[int] = None
    distinct: bool = False


@dataclass
class QuerySpec:
    select: List[str] = field(default_factory=list)
    tables: List[str] = field(default_factory=list)      # FROM/JOIN 顺序
    joins: List[Tuple[str, str, str, str]] = field(default_factory=list)  # (t1,c1,t2,c2)
    where: List[WhereCond] = field(default_factory=list)
    group_by: List[str] = field(default_factory=list)
    having: List[str] = field(default_factory=list)
    order_by: List[str] = field(default_factory=list)
    limit: Optional[int] = None
    distinct: bool = False
    use_alias: bool = True


def render(spec: QuerySpec, schema: Schema) -> str:
    """把 QuerySpec 渲染成可执行的 MySQL8 SQL。"""
    alias_of = {}
    for i, t in enumerate(spec.tables):
        alias_of[t] = schema.tables[t].alias if spec.use_alias else t

    # FROM 与 JOIN
    if len(spec.tables) == 1:
        t = spec.tables[0]
        from_sql = f"FROM {t}" + (f" {alias_of[t]}" if spec.use_alias else "")
    else:
        t0 = spec.tables[0]
        parts = [f"FROM {t0} {alias_of[t0]}"]
        for (t1, c1, t2, c2) in spec.joins:
            parts.append(
                f"JOIN {t2} {alias_of[t2]} ON {alias_of[t1]}.{c1} = {alias_of[t2]}.{c2}"
            )
        from_sql = "\n".join(parts)

    lines = []
    head = "SELECT DISTINCT" if spec.distinct else "SELECT"
    lines.append(head)
    lines.append("    " + ",\n    ".join(spec.select))
    lines.append(from_sql)

    if spec.where:
        conds = [c.to_sql() for c in spec.where]
        lines.append("WHERE\n    " + "\n    AND ".join(conds))

    if spec.group_by:
        lines.append("GROUP BY\n    " + ", ".join(spec.group_by))
    if spec.having:
        lines.append("HAVING\n    " + "\n    AND ".join(spec.having))
    if spec.order_by:
        lines.append("ORDER BY\n    " + ", ".join(spec.order_by))
    if spec.limit is not None:
        lines.append(f"LIMIT {spec.limit}")

    return "\n".join(lines) + ";"
