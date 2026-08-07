# -*- coding: utf-8 -*-
"""
第三版 Text-to-SQL 数据生成器 主入口。

流程:
  schema.json → Schema(元数据) → 连接 MySQL 取真实值(grounding)
  → SpecFactory 生成 QuerySpec 语义规格 → engine.render 渲染 SQL
  → QuestionGenerator 由同一规格生成中文问句
  → 组装 instruction/input/output 写入 train.json → 抽样回执行验 SQL
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pymysql

from .builders import SkipIntent, SpecFactory
from .engine import render
from .grounding import load_grounding
from .model import load_schema
from .questions import QuestionGenerator

# 顶层目录路径
_REPO = Path(__file__).resolve().parent.parent.parent          # 仓库根
_SQL_MAIN = Path(__file__).resolve().parent.parent            # sql_main
SCHEMA_PATH = _SQL_MAIN / "schema.json"
DEFAULT_OUT = _REPO / "dataset" / "train.json"

MYSQL_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "041223",
    "database": "car_sales",
    "charset": "utf8mb4",
}

# instruction 措辞多样性
INSTRUCTIONS = [
    "根据数据库结构生成SQL",
    "请根据数据库结构编写SQL查询",
    "根据数据库表结构写出对应的SQL语句",
    "把下面的用户问题转换成SQL",
    "你是数据库专家,请根据数据库结构生成SQL",
    "请为下面的问题生成正确的SQL",
    "根据数据库结构,把问题翻译成SQL",
    "请根据给定的数据库结构生成对应的SQL语句",
    "请将下面的中文问题改写为SQL查询语句",
]

# 每种意图生成多少条
BUILD_PLAN = [
    ("build_select", 140),
    ("build_select_all", 40),
    ("build_count", 30),
    ("build_distinct", 25),
    ("build_where", 500),
    ("build_agg_group", 180),
    ("build_agg_having", 90),
    ("build_topk", 110),
    ("build_join", 600),
    ("build_view", 200),
]


def build_one(factory, builder_name, rng):
    """调用构建器,最多重试若干次。"""
    for _ in range(50):
        try:
            return getattr(factory, builder_name)()
        except SkipIntent:
            continue
        except Exception:
            continue
    return None


def generate_samples(factory, rng):
    samples = []  # (question, sql, intent)
    for builder_name, n in BUILD_PLAN:
        made = 0
        tries = 0
        while made < n and tries < n * 30:
            tries += 1
            res = build_one(factory, builder_name, rng)
            if res is None:
                break
            spec, hint = res
            sql = render(spec, factory.schema)
            q = QuestionGenerator(rng).generate(hint)
            samples.append((q, sql, hint.intent))
            made += 1
    return samples


def validate(samples, n=30, config=None):
    """回执行抽样 SQL,确认生成语句可运行。"""
    config = config or MYSQL_CONFIG
    rng = random.Random(2024)
    pool = [s for s in samples if s[1].strip()]
    chosen = rng.sample(pool, min(n, len(pool)))
    conn = pymysql.connect(**config)
    ok = 0
    try:
        cur = conn.cursor()
        for q, sql, intent in chosen:
            try:
                cur.execute(sql)
                cur.fetchall()
                ok += 1
            except Exception as e:
                print("=" * 60)
                print(f"[执行失败] intent={intent}\n问题: {q}\nSQL:\n{sql}\n错误: {e}")
    finally:
        conn.close()
    return ok, len(chosen)


def main():
    parser = argparse.ArgumentParser(description="第三版 Text-to-SQL 数据生成器")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--no-validate", action="store_true", help="跳过 SQL 回执行校验")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    print("[1/4] 读取 schema.json ...")
    schema = load_schema(str(SCHEMA_PATH))
    print(f"      {len(schema.tables)} 张表, {len(schema.relationships)} 条外键关系")

    print("[2/4] 连接 MySQL 提取真实数据值 ...")
    grounding = load_grounding(schema, MYSQL_CONFIG, rng)
    factory = SpecFactory(schema, grounding, rng)

    print("[3/4] 生成语义规格 + SQL + 问句 ...")
    samples = generate_samples(factory, rng)
    rng.shuffle(samples)

    # 去重(问题文本重复则丢弃)
    seen = set()
    uniq = []
    for q, sql, intent in samples:
        if q in seen:
            continue
        seen.add(q)
        uniq.append((q, sql, intent))
    samples = uniq

    schema_text = schema.to_text()
    dataset = []
    for q, sql, intent in samples:
        dataset.append({
            "instruction": rng.choice(INSTRUCTIONS),
            "input": schema_text + "\n用户问题:\n" + q,
            "output": sql,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=1)
    print(f"      已写入 {out_path}({len(dataset)} 条)")

    # 意图分布
    dist = Counter(intent for _, _, intent in samples)
    print("\n[意图分布]")
    for k, v in dist.most_common():
        print(f"  {k:<16} {v}")

    if not args.no_validate:
        print("\n[4/4] 回执行校验 SQL ...")
        ok, total = validate(samples, n=40)
        print(f"      校验通过 {ok}/{total}")
    else:
        print("\n[4/4] 已跳过 SQL 校验(--no-validate)")

    print("\n样例:")
    for q, sql, intent in samples[:3]:
        print("-" * 60)
        print(f"[{intent}] {q}")
        print(sql)
    print("\n生成完成!")


if __name__ == "__main__":
    main()
