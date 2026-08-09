# -*- coding: utf-8 -*-
"""
Text-to-SQL 基线评测脚本(微调前用未微调的 Qwen2.5-1.5B 打分)。

流程:
  train.json 按 seed 采样评测集 → 逐条构造 prompt 让模型生成 SQL
  → 保存预测 json → 打分:EM 精确匹配 + EX 执行准确率(连 MySQL 回执行)

用法(注意用 text1 环境):
    D:/anaconda/anaconda3/envs/text1/python.exe test/eval_baseline.py --limit 100
    D:/anaconda/anaconda3/envs/text1/python.exe test/eval_baseline.py --limit 100 --no-mysql
    D:/anaconda/anaconda3/envs/text1/python.exe test/eval_baseline.py --rescore test/pred_baseline.json

说明:
  - 评测集按 seed 采样并记录原始索引 idx,日后 SFT 时按 idx 从训练集剔除,避免泄露。
  - 执行打分只运行 SELECT/WITH 开头的语句,绝不执行 DML/DDL。
  - gold 执行失败的样本不计入 EX 分母(不归罪模型)。
"""
import argparse
import json
import random
import re
import sys
from decimal import Decimal

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

MYSQL_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "041223",
    "database": "car_sales",
    "charset": "utf8mb4",
}

_DEFAULT_MODEL = r"D:\models\Qwen\Qwen2.5-1.5B-Instruct"


# ---------------------------------------------------------------
# SQL 抽取与归一化
# ---------------------------------------------------------------

def _startswith_sql(s: str) -> bool:
    return s.lower().startswith(("select", "with"))


def _extract_sql(text: str) -> str:
    """从模型回复里抽出 SQL:优先取 ``` 代码块,否则从 SELECT/WITH 关键字截取。"""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        for i in range(1, len(parts), 2):
            block = parts[i]
            if "\n" in block:
                first, rest = block.split("\n", 1)
            else:
                first, rest = "", block
            if first.strip().lower() in ("sql", "mysql", ""):
                rest = rest.strip()
                if _startswith_sql(rest):
                    return rest
    m = re.search(r"\b(SELECT|WITH)\b", t, re.IGNORECASE)
    if m:
        sub = t[m.start():]
        idx = sub.rfind(";")
        if idx != -1:
            sub = sub[:idx + 1]
        return sub.strip()
    return t


def _normalize_sql(sql: str) -> str:
    """EM 用的文本归一化:折叠空白、去尾分号、统一小写。"""
    s = sql.strip()
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(";").strip().lower()


# ---------------------------------------------------------------
# 执行比对
# ---------------------------------------------------------------

def _cell_norm(v) -> str:
    if v is None:
        return "<NULL>"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float, Decimal)):
        f = float(v)
        if f == int(f):
            return str(int(f))
        return ("%.6f" % f).rstrip("0").rstrip(".")
    if hasattr(v, "strftime"):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    return str(v)


def _exec_rows(cur, sql):
    """执行 SELECT,返回归一化后的行列表。报错则抛出。"""
    cur.execute(sql)
    rows = cur.fetchall()
    return [tuple(_cell_norm(c) for c in row) for row in rows]


def _rows_equal(a, b) -> bool:
    """按多集比较:排序后比较(保留重复行)。"""
    return sorted(a) == sorted(b)


# ---------------------------------------------------------------
# 打分
# ---------------------------------------------------------------

def _score_em(samples):
    for s in samples:
        s["em"] = (_normalize_sql(s["gold"]) == _normalize_sql(s["pred"]))


def _score_ex(samples):
    """执行打分:gold 失败则 ex 置 None(不计分母),pred 失败或不等则 False。"""
    import pymysql
    conn = pymysql.connect(**MYSQL_CONFIG)
    try:
        cur = conn.cursor()
        for s in samples:
            gold, pred = s["gold"], s["pred"]
            try:
                gold_rows = _exec_rows(cur, gold)
            except Exception as e:
                s["ex"] = None
                s["gold_error"] = str(e)
                continue
            if not _startswith_sql(pred):
                s["ex"] = False
                s["pred_error"] = "非 SELECT/WITH 语句,已跳过执行"
                continue
            try:
                pred_rows = _exec_rows(cur, pred)
            except Exception as e:
                s["ex"] = False
                s["pred_error"] = str(e)
                continue
            s["ex"] = _rows_equal(gold_rows, pred_rows)
    finally:
        conn.close()


def _save(payload, samples, out_path):
    """把(含打分字段的)样本与 meta/summary 一起写入 json。"""
    payload["samples"] = [
        {k: v for k, v in s.items() if k != "entry"}
        for s in samples
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"      已写入 {out_path}")


def _summary(samples):
    n = len(samples)
    em_ok = sum(1 for s in samples if s["em"])
    ex_ok = sum(1 for s in samples if s.get("ex") is True)
    ex_total = sum(1 for s in samples if s.get("ex") is not None)
    gold_failed = sum(1 for s in samples if s.get("gold_error"))
    pred_failed = sum(1 for s in samples if s.get("pred_error"))
    return {
        "total": n,
        "em": round(em_ok / n, 4) if n else 0.0,
        "em_ok": em_ok,
        "ex": round(ex_ok / ex_total, 4) if ex_total else 0.0,
        "ex_ok": ex_ok,
        "ex_total_valid": ex_total,
        "gold_failed": gold_failed,
        "pred_failed": pred_failed,
    }


def print_report(summary, samples, head=3):
    print("=" * 70)
    print("基线评测结果")
    print("=" * 70)
    print(f"总样本数        : {summary['total']}")
    print(f"EM 精确匹配率   : {summary['em']:.1%}  ({summary['em_ok']}/{summary['total']})")
    print(f"EX 执行准确率   : {summary['ex']:.1%}  ({summary['ex_ok']}/{summary['ex_total_valid']})")
    print(f"  - gold 执行失败剔除: {summary['gold_failed']}")
    print(f"  - pred 执行失败/跳过: {summary['pred_failed']}")

    wrong = [s for s in samples if not s.get("em")]
    print("\n错误样例示例(前 %d 条):" % head)
    for s in wrong[:head]:
        print("-" * 70)
        print(f"[idx={s['idx']}] {s['question']}")
        print("  gold:", s["gold"].replace("\n", " "))
        print("  pred:", s["pred"].replace("\n", " "))
        if s.get("pred_error"):
            print("  执行错误:", s["pred_error"])
        elif s.get("gold_error"):
            print("  gold 执行错误:", s["gold_error"])
        print("  EM:", s["em"], " EX:", s.get("ex"))


# ---------------------------------------------------------------
# 推理
# ---------------------------------------------------------------

def load_model(model_path, lora_path=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"加载 tokenizer: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    print("加载模型(fp16, device_map=auto)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    if lora_path:
        from peft import PeftModel
        print(f"挂载 LoRA adapter: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    print(f"模型就绪, device: {model.device}")
    return tokenizer, model


def build_prompt(entry) -> list:
    """构造与 train.json 一致的 prompt:instruction 作为 system,input 作为 user。"""
    return [
        {"role": "system", "content": entry["instruction"]},
        {"role": "user", "content": entry["input"]},
    ]


def run_inference(tokenizer, model, samples, max_new_tokens):
    for i, s in enumerate(samples, 1):
        messages = build_prompt(s["entry"])
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        answer = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                  skip_special_tokens=True)
        s["raw"] = answer
        s["pred"] = _extract_sql(answer)
        if i % 10 == 0 or i == len(samples):
            print(f"  生成 {i}/{len(samples)}")
            sys.stdout.flush()


# ---------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Text-to-SQL 基线评测")
    parser.add_argument("--model-path", default=_DEFAULT_MODEL)
    parser.add_argument("--lora", default=None, help="LoRA adapter 目录,加载 base + adapter")
    parser.add_argument("--data", default="dataset/train.json")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--out", default="test/pred_baseline.json")
    parser.add_argument("--max-new-tokens", type=int, default=700)
    parser.add_argument("--no-mysql", action="store_true", help="跳过 EX 执行打分")
    parser.add_argument("--rescore", metavar="PATH", help="只对已有预测 json 重新打分,不重新推理")
    args = parser.parse_args()

    if args.rescore:
        print(f"[rescore] 读取 {args.rescore} ...")
        with open(args.rescore, "r", encoding="utf-8") as f:
            data = json.load(f)
        samples = data["samples"]
        for s in samples:
            s["ex"] = None
            s["gold_error"] = None
            s["pred_error"] = None
        _score_em(samples)
        if not args.no_mysql:
            print("连接 MySQL 执行打分...")
            _score_ex(samples)
        summary = _summary(samples)
        data["summary"] = summary
        _save(data, samples, args.rescore)
        print_report(summary, samples)
        return

    # ---------- 采样评测集 ----------
    print(f"[1/4] 读取 {args.data} ...")
    with open(args.data, "r", encoding="utf-8") as f:
        data = json.load(f)
    rng = random.Random(args.seed)
    idxs = rng.sample(range(len(data)), min(args.limit, len(data)))
    samples = []
    for idx in idxs:
        entry = data[idx]
        question = entry["input"].rsplit("用户问题:", 1)[-1].strip()
        samples.append({
            "idx": idx,
            "question": question,
            "instruction": entry["instruction"],
            "gold": entry["output"],
            "entry": entry,
        })
    print(f"      评测集 {len(samples)} 条(seed={args.seed})")

    # ---------- 推理 ----------
    print("[2/4] 加载模型并生成 SQL ...")
    tokenizer, model = load_model(args.model_path, lora_path=args.lora)
    run_inference(tokenizer, model, samples, args.max_new_tokens)

    # ---------- 保存预测 ----------
    print("[3/4] 保存预测 ...")
    payload = {
        "meta": {
            "model_path": args.model_path,
            "lora": args.lora,
            "data": args.data,
            "limit": len(samples),
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
        },
        "samples": [],
        "summary": {},
    }
    _save(payload, samples, args.out)

    # ---------- 打分 ----------
    print("[4/4] 打分 ...")
    _score_em(samples)
    if not args.no_mysql:
        print("      连接 MySQL 执行打分...")
        _score_ex(samples)
    summary = _summary(samples)
    payload["summary"] = summary
    _save(payload, samples, args.out)
    print_report(summary, samples)
    print("\n评测完成!")


if __name__ == "__main__":
    main()
