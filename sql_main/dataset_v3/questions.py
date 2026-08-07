
# -*- coding: utf-8 -*-
"""
自然语言问句生成:根据 SpecHint(与 SQL 同源的语义提示)生成中文问句。

因为问句和 SQL 都来自同一个 QuerySpec,两者天然一致;
这里的"模板"只作用于自然语言措辞,不涉及任何 SQL 写法。
"""
from __future__ import annotations

from typing import List

from .engine import SpecHint

# 实体名词:问句里"前3个/前3名"的量词
_ENTITY_NOUN = {
    "客户": "客户",
    "销售顾问": "销售顾问",
    "员工": "员工",
}

_PREFIX = ["", "请", "帮我", "麻烦"]

_VERBS = {
    "=": ["为", "等于", "是"],
    "!=": ["不为", "不等于"],
    ">": ["大于", "高于", "超过"],
    ">=": ["不低于", "大于等于"],
    "<": ["小于", "低于"],
    "<=": ["不超过", "小于等于"],
}


class QuestionGenerator:
    def __init__(self, rng):
        self.rng = rng

    def _pick(self, items):
        return items[self.rng.randrange(len(items))]

    def _pre(self, s: str) -> str:
        p = self._pick(_PREFIX)
        return (p + s) if p else s

    def generate(self, hint: SpecHint) -> str:
        method = getattr(self, f"_q_{hint.intent}")
        q = method(hint)
        return self._pre(q)

    # ---------- 辅助 ----------

    def _join(self, items: List[str]) -> str:
        return "、".join(items)

    def _sel_labels(self, hint: SpecHint, skip_star: bool = True) -> List[str]:
        labels = [label for (expr, label) in hint.selects]
        if skip_star:
            labels = [l for l in labels if l not in ("全部字段", "*")]
        return labels

    def _table(self, hint: SpecHint, idx: int = 0) -> str:
        return hint.tables[idx][1]

    def _cond(self, col_label: str, op: str, value: str) -> str:
        if op == "BETWEEN":
            return self._pick([
                f"{col_label}在{value}之间",
                f"{col_label}在{value}范围内",
            ])
        if op == "IN":
            return self._pick([
                f"{col_label}为{value}",
                f"{col_label}是{value}",
                f"{col_label}属于{value}",
            ])
        if op == "LIKE":
            return self._pick([
                f"{col_label}包含{value}",
                f"{col_label}中含有{value}",
            ])
        if op == "IS NULL":
            return self._pick([
                f"{col_label}为空",
                f"{col_label}尚未填写",
                f"未填写{col_label}",
            ])
        if op == "IS NOT NULL":
            return self._pick([
                f"{col_label}不为空",
                f"{col_label}已填写",
            ])
        verbs = _VERBS.get(op, [op])
        return self._pick([f"{col_label}{v}{value}" for v in verbs])

    def _conds(self, hint: SpecHint) -> List[str]:
        return [self._cond(cl, op, v) for (cl, op, v) in hint.where]

    def _agg_word(self, label: str) -> str:
        """把聚合标签转成问句里自然的说法。"""
        for a in ("合计",):
            if label.endswith(a):
                base = label[: -len(a)]
                return self._pick([f"{base}总额", f"{base}合计", f"总{base}"])
        if label == "数量":
            return self._pick(["数量", "个数", "记录数"])
        if label.startswith("平均"):
            return label
        if label.startswith("最高") or label.startswith("最低"):
            return label
        return label

    # ---------- 各意图 ----------

    def _q_select(self, hint: SpecHint) -> str:
        t = self._table(hint)
        cols = self._join(self._sel_labels(hint))
        if len(hint.selects) == 1 and hint.selects[0][0] == "*":
            return self._pick([
                f"查询{t}表中的所有信息",
                f"查看{t}表的全部记录",
                f"列出{t}表的全部数据",
            ])
        return self._pick([
            f"查询{t}表中的{cols}",
            f"查看{t}表的{cols}",
            f"列出{t}表中的{cols}",
            f"从{t}表中查询{cols}",
            f"查询{t}的{cols}",
        ])

    def _q_select_all(self, hint: SpecHint) -> str:
        t = self._table(hint)
        return self._pick([
            f"查询{t}表中的所有信息",
            f"查看{t}表的全部记录",
            f"列出{t}表的全部数据",
            f"查询{t}表的所有字段",
        ])

    def _q_count(self, hint: SpecHint) -> str:
        t = self._table(hint)
        return self._pick([
            f"查询{t}表共有多少条记录",
            f"统计{t}表中的数据数量",
            f"查询{t}表有多少条数据",
            f"{t}表的记录总数是多少",
            f"统计一下{t}表的数量",
        ])

    def _q_distinct(self, hint: SpecHint) -> str:
        t = self._table(hint)
        col = hint.selects[0][1] if hint.selects else ""
        return self._pick([
            f"查询{t}表中有哪些不同的{col}",
            f"列出{t}表中所有不重复的{col}",
            f"查看{t}表一共有哪些{col}",
            f"查询{t}表中都有哪些{col}",
        ])

    def _q_where(self, hint: SpecHint) -> str:
        t = self._table(hint)
        conds = self._conds(hint)
        if len(conds) == 1:
            cond = conds[0]
        else:
            cond = "、".join(conds)
        labels = self._sel_labels(hint)
        if labels:
            target = self._join(labels)
            return self._pick([
                f"查询{cond}的{t}的{target}",
                f"查询{cond}的{t}的{target}信息",
                f"找出{cond}的{t}的{target}",
                f"查询{cond}的{t}记录中的{target}",
            ])
        return self._pick([
            f"查询{cond}的{t}",
            f"找出{cond}的{t}",
            f"列出{cond}的{t}",
            f"查询{t}中{cond}的记录",
            f"查询所有{cond}的{t}",
        ])

    def _q_agg_group(self, hint: SpecHint) -> str:
        t = self._table(hint)
        g = hint.group_cols[0][1] if hint.group_cols else ""
        agg = self._agg_word(hint.selects[-1][1]) if hint.selects else "数量"
        return self._pick([
            f"按{g}分组统计{agg}",
            f"查询每个{g}对应的{agg}",
            f"统计各{g}的{agg}",
            f"分别统计每个{g}的{agg}",
            f"查询各个{g}的{agg}",
        ])

    def _q_agg_having(self, hint: SpecHint) -> str:
        g = hint.group_cols[0][1] if hint.group_cols else ""
        cond = hint.having[0] if hint.having else ""
        return self._pick([
            f"查询{cond}的{g}",
            f"找出{cond}的{g}",
            f"统计各{g},只保留{cond}的组",
        ])

    def _q_topk(self, hint: SpecHint) -> str:
        g = hint.group_cols[0][1] if hint.group_cols else ""
        agg = self._agg_word(hint.order[0][1]) if hint.order else "数量"
        k = hint.limit or 3
        return self._pick([
            f"查询{agg}最高的前{k}个{g}",
            f"按{agg}从高到低排列,取前{k}个{g}",
            f"{agg}排名前{k}的{g}",
            f"查询{agg}排名前{k}的{g}",
        ])

    def _q_join_select(self, hint: SpecHint) -> str:
        start = hint.tables[0][1]
        end = hint.tables[-1][1]
        labels = self._sel_labels(hint)
        if len(hint.tables) >= 3:
            return self._pick([
                f"查询{self._join([start, end])}之间的关联信息",
                f"关联查询{start}与{end},列出{self._join(labels)}",
                f"查询{self._join(labels)},需要关联{start}和{end}",
            ])
        return self._pick([
            f"查询每个{start}对应的{end}",
            f"查询{start}与{end}的对应关系",
            f"查询{self._join(labels)},关联{start}和{end}",
            f"列出{start}对应的{end}",
        ])

    def _q_join_where(self, hint: SpecHint) -> str:
        end = hint.tables[-1][1]
        cond = self._conds(hint)[0] if hint.where else ""
        labels = self._sel_labels(hint)
        if labels:
            target = self._join(labels)
            return self._pick([
                f"查询{cond}的{end}的{target}",
                f"查询{cond}的{end}中{target}",
                f"查询{cond}所对应的{end}的{target}",
            ])
        return self._pick([
            f"查询{cond}的{end}",
            f"{cond}的{end}有哪些",
            f"列出{cond}的{end}",
            f"查询{cond}所对应的{end}",
        ])

    def _q_join_agg_group(self, hint: SpecHint) -> str:
        g = hint.group_cols[0][1] if hint.group_cols else ""
        agg = self._agg_word(hint.selects[-1][1]) if hint.selects else "数量"
        return self._pick([
            f"统计各{g}的{agg}",
            f"查询每个{g}对应的{agg}",
            f"按{g}汇总{agg}",
            f"查询各{g}的{agg}",
        ])

    def _q_join_topk(self, hint: SpecHint) -> str:
        g = hint.group_cols[0][1] if hint.group_cols else ""
        agg = self._agg_word(hint.order[0][1]) if hint.order else "数量"
        k = hint.limit or 3
        return self._pick([
            f"查询{agg}最高的前{k}个{g}",
            f"{agg}排名前{k}的{g}",
            f"按{agg}从高到低排序,取前{k}个{g}",
            f"查询{agg}排名前{k}的{g}",
        ])

    def _q_join_count(self, hint: SpecHint) -> str:
        end = hint.tables[-1][1]
        cond = self._conds(hint)[0] if hint.where else ""
        return self._pick([
            f"查询{cond}的{end}有多少个",
            f"统计{cond}的{end}数量",
            f"{cond}下共有多少个{end}",
            f"查询{cond}对应多少个{end}",
        ])

    # ---------- 视图 ----------

    def _q_view_select(self, hint: SpecHint) -> str:
        t = self._table(hint)
        cols = self._join(self._sel_labels(hint))
        if not cols:
            return self._pick([f"查询{t}表中的所有信息", f"查看{t}表的全部记录"])
        return self._pick([
            f"查询{t}表中的{cols}",
            f"查看{t}的{cols}",
            f"列出{t}表中的{cols}",
            f"从{t}表中查询{cols}",
        ])

    def _q_view_where(self, hint: SpecHint) -> str:
        t = self._table(hint)
        cond = self._conds(hint)[0] if hint.where else ""
        labels = self._sel_labels(hint)
        if labels:
            return self._pick([
                f"查询{cond}的{t}的{self._join(labels)}",
                f"查询{cond}的{t}记录中的{self._join(labels)}",
                f"找出{cond}的{t}",
            ])
        return self._pick([
            f"查询{cond}的{t}",
            f"列出{cond}的{t}",
            f"查询所有{cond}的{t}",
        ])

    def _q_view_topk(self, hint: SpecHint) -> str:
        entity_raw = hint.selects[0][1] if hint.selects else ""
        order = hint.order[0][1] if hint.order else ""
        k = hint.limit or 3
        entity = _ENTITY_NOUN.get(entity_raw, entity_raw)
        unit = "名" if entity in ("客户", "销售顾问", "员工") else "个"
        return self._pick([
            f"查询{order}最高的前{k}{unit}{entity}",
            f"{order}排名前{k}的{entity}",
            f"按{order}从高到低排序,取前{k}{unit}{entity}",
            f"查询{order}排名前{k}的{entity}",
        ])
