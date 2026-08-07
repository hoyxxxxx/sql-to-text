# -*- coding: utf-8 -*-
"""
数据接地:连接 MySQL,提取每张表的真实字段值。

让生成的 WHERE 条件使用真实存在的值(品牌名、车型、状态枚举、价格/日期范围),
从而保证 SQL 可执行、问题与数据库内容一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pymysql

from .model import Schema

MAX_VALUES = 15          # 每列最多保留的去重值个数
SCAN_LIMIT = 3000        # 每表扫描行数


@dataclass
class ColGrounding:
    values: List = field(default_factory=list)          # 去重后的真实值(非空)
    has_null: bool = False
    num_min: Optional[float] = None
    num_max: Optional[float] = None

    def pick(self, rng) -> object:
        if not self.values:
            return None
        return rng.choice(self.values)


class Grounding:
    def __init__(self, schema: Schema, by_table: Dict[str, Dict[str, ColGrounding]]):
        self.schema = schema
        self.by_table = by_table

    def cols(self, table: str) -> Dict[str, ColGrounding]:
        return self.by_table.get(table, {})

    def col(self, table: str, col: str) -> Optional[ColGrounding]:
        return self.by_table.get(table, {}).get(col)

    def pick(self, table: str, col: str, rng) -> object:
        g = self.col(table, col)
        if g is None:
            return None
        return g.pick(rng)


def load_grounding(schema: Schema, config: dict, rng) -> Grounding:
    conn = pymysql.connect(**config)
    try:
        cur = conn.cursor()
        by_table: Dict[str, Dict[str, ColGrounding]] = {}

        for tname, table in schema.tables.items():
            if table.is_view:
                by_table[tname] = _ground_view(cur, tname, table)
                continue

            cols = [c.name for c in table.columns]
            if not cols:
                continue
            colsel = ", ".join(f"`{c}`" for c in cols)
            cur.execute(f"SELECT {colsel} FROM `{tname}` LIMIT {SCAN_LIMIT}")
            rows = cur.fetchall()

            tmap: Dict[str, ColGrounding] = {}
            for i, cname in enumerate(cols):
                g = ColGrounding()
                seen = set()
                for row in rows:
                    v = row[i]
                    if v is None:
                        g.has_null = True
                        continue
                    key = str(v)
                    if key not in seen:
                        seen.add(key)
                        g.values.append(v)
                        if len(g.values) >= MAX_VALUES:
                            break
                # 数值列:统计 min / max
                col_def = table.col(cname)
                if col_def and col_def.is_numeric:
                    nums = [float(r[i]) for r in rows if r[i] is not None]
                    if nums:
                        g.num_min = min(nums)
                        g.num_max = max(nums)
                tmap[cname] = g
            by_table[tname] = tmap
        return Grounding(schema, by_table)
    finally:
        conn.close()


def _ground_view(cur, tname: str, table) -> Dict[str, ColGrounding]:
    """视图:直接查询,处理中文列名。"""
    cols = [c.name for c in table.columns]
    tmap: Dict[str, ColGrounding] = {}
    for cname in cols:
        tmap[cname] = ColGrounding()
    if not cols:
        return tmap
    colsel = ", ".join(f"`{c}`" for c in cols)
    try:
        cur.execute(f"SELECT {colsel} FROM `{tname}` LIMIT {SCAN_LIMIT}")
        rows = cur.fetchall()
    except Exception:
        return tmap
    for i, cname in enumerate(cols):
        g = tmap[cname]
        seen = set()
        for row in rows:
            v = row[i]
            if v is None:
                g.has_null = True
                continue
            key = str(v)
            if key not in seen:
                seen.add(key)
                g.values.append(v)
                if len(g.values) >= MAX_VALUES:
                    break
        col_def = table.col(cname)
        if col_def and col_def.is_numeric:
            nums = [float(r[i]) for r in rows if r[i] is not None]
            if nums:
                g.num_min = min(nums)
                g.num_max = max(nums)
    return tmap
