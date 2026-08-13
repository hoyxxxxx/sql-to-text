# -*- coding: utf-8 -*-
"""
Qwen2.5-1.5B LoRA 领域微调脚本(Text-to-SQL)。

流程:
  train.json → 剔除评测集(test/pred_baseline.json 中的 idx) → 组装 chat 对话
  → 前缀法损失掩码(只对答案算 loss) → peft LoRA → transformers.Trainer 训练
  → 保存 LoRA adapter

用法(必须用 text1 环境):
    冒烟(8 条,验证链路):
        D:/anaconda/anaconda3/envs/text1/python.exe sft_train.py --max-train-samples 8 --epochs 1
    完整训练(1706 条 × 3 epochs,4060 上实测约 4.5 小时):
        D:/anaconda/anaconda3/envs/text1/python.exe sft_train.py
    训练后评测:
        D:/anaconda/anaconda3/envs/text1/python.exe test/eval_baseline.py --lora outputs/lora_qwen_sql --limit 100

说明:
  - 只保存 LoRA adapter(约 10MB),评估时用 base + adapter(见 eval_baseline.py --lora)。
  - max_seq_length 默认 2048,已覆盖全部样本(prompt+answer 最大 1988),不会截断问题。
"""
import argparse
import json
import os
import sys
from pathlib import Path

from transformers import TrainerCallback

from peft import PeftModel

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_DEFAULT_MODEL = r"D:\models\Qwen\Qwen2.5-1.5B-Instruct"


# ---------------------------------------------------------------
# 回调:把 loss 显式写进日志(重定向到文件时 tqdm 不会显示 loss)
# ---------------------------------------------------------------

class LossLoggerCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            print(f"[step {state.global_step}] loss={logs.get('loss')} "
                  f"lr={logs.get('learning_rate')}", flush=True)


def _latest_checkpoint(out_dir):
    """找到 out_dir 中步数最大的 checkpoint-* 目录;没有则返回 None。"""
    if not os.path.isdir(out_dir):
        return None
    cps = [d for d in os.listdir(out_dir) if d.startswith("checkpoint-")]
    if not cps:
        return None
    cps.sort(key=lambda d: int(d.split("-")[-1]))
    return os.path.join(out_dir, cps[-1])


# ---------------------------------------------------------------
# 数据准备:剔除评测集 + 组装样本
# ---------------------------------------------------------------

def load_train_entries(data_path, exclude_path):
    """读 train.json,剔除评测集 idx,返回 (entries, eval_idxs)。"""
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    eval_idxs = set()
    if exclude_path and os.path.exists(exclude_path):
        with open(exclude_path, "r", encoding="utf-8") as f:
            pred = json.load(f)
        eval_idxs = {s["idx"] for s in pred.get("samples", [])}
    kept = [x for i, x in enumerate(data) if i not in eval_idxs]
    print(f"数据: 共 {len(data)} 条,剔除评测集 {len(eval_idxs)} 条,训练集 {len(kept)} 条")
    return kept, eval_idxs


def build_sample(tokenizer, entry, max_seq_len):
    """把一条 (instruction, input, output) 转成 (input_ids, attention_mask, labels)。
    前缀法:prompt(含 <|im_start|>assistant\n)是完整序列的精确前缀,答案区只算损失。"""
    msgs = [
        {"role": "system", "content": entry["instruction"]},
        {"role": "user", "content": entry["input"]},
        {"role": "assistant", "content": entry["output"]},
    ]
    prompt_msgs = msgs[:2]
    prompt = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    if len(full) > max_seq_len:
        return None  # 超出长度,丢弃(当前 2048 全覆盖,正常不会发生)
    if full[: len(prompt)] != prompt:
        return None  # 前缀校验失败,丢弃该条
    labels = [-100] * len(prompt) + full[len(prompt):]
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": labels,
    }


def make_dataset(tokenizer, entries, max_seq_len):
    import torch

    samples = []
    dropped = 0
    for e in entries:
        s = build_sample(tokenizer, e, max_seq_len)
        if s is None:
            dropped += 1
            continue
        samples.append(s)
    if dropped:
        print(f"丢弃 {dropped} 条(超长或前缀校验失败)")

    class SFTDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(samples)

        def __getitem__(self, i):
            return samples[i]

    return SFTDataset()


def collate_fn(tokenizer):
    pad_id = tokenizer.pad_token_id

    def _collate(batch):
        import torch

        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad)
            attention_mask.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


# ---------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Qwen2.5-1.5B LoRA 领域微调")
    parser.add_argument("--model-path", default=_DEFAULT_MODEL)
    parser.add_argument("--data", default="dataset/train.json")
    parser.add_argument("--exclude", default="test/pred_baseline.json",
                        help="评测集 json,其 idx 从训练数据中剔除")
    parser.add_argument("--out", default="outputs/lora_qwen_sql", help="LoRA adapter 保存目录")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--no-grad-ckpt", action="store_true",
                        help="关闭梯度检查点(更省时间,更费显存)")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="冒烟用:只取前 N 条训练")
    parser.add_argument("--resume", action="store_true",
                        help="从 output_dir 中最新的检查点续训")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model

    set_seed(args.seed)

    # ---------- 数据 ----------
    print("[1/5] 准备训练数据 ...")
    entries, eval_idxs = load_train_entries(args.data, args.exclude)
    if args.max_train_samples:
        entries = entries[: args.max_train_samples]
        print(f"      冒烟模式:仅取前 {len(entries)} 条")
    with open("dataset/train_sft.json", "w", encoding="utf-8") as f:
        json.dump([e for e in entries], f, ensure_ascii=False, indent=1)
    print(f"      已存档训练子集 dataset/train_sft.json ({len(entries)} 条)")

    # ---------- 模型与分词 ----------
    print(f"[2/5] 加载 tokenizer + 模型 ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # ---------- LoRA ----------
    out_dir = Path(args.out)
    if args.resume:
        # torch 2.3.1 禁用了 torch.load(Trainer 续训依赖它),这里改用 safetensors
        # 只恢复 adapter 权重、重建优化器,不加载 optimizer/scheduler 状态。
        cp_dir = _latest_checkpoint(out_dir)
        if cp_dir is None:
            raise SystemExit(f"[--resume] {out_dir} 下没有 checkpoint-* 检查点")
        print(f"[3/5] 续训:加载 {cp_dir} 的 adapter 权重(优化器重建)")
        model = PeftModel.from_pretrained(model, cp_dir, is_trainable=True)
    else:
        print("[3/5] 应用 LoRA ...")
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # ---------- 数据集 ----------
    train_dataset = make_dataset(tokenizer, entries, args.max_seq_len)

    # ---------- 训练 ----------
    print(f"[4/5] 开始训练 ...")
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        fp16=True,
        gradient_checkpointing=not args.no_grad_ckpt,
        logging_steps=10,
        save_strategy="steps",
        save_steps=50,
        remove_unused_columns=False,
        seed=args.seed,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate_fn(tokenizer),
        callbacks=[LossLoggerCallback()],
    )
    trainer.train()

    # ---------- 保存 adapter ----------
    print(f"[5/5] 保存 LoRA adapter 到 {out_dir} ...")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"      已保存: adapter_model.safetensors + adapter_config.json + tokenizer")
    print("\n训练完成!用以下命令评测:")
    print(f"  D:/anaconda/anaconda3/envs/text1/python.exe test/eval_baseline.py --lora {out_dir} --limit 100")


if __name__ == "__main__":
    main()
