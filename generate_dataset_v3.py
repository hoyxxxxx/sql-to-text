# -*- coding: utf-8 -*-
"""
第三版 Text-to-SQL 数据生成器 启动脚本。

用法(在项目根目录执行):
    python generate_dataset_v3.py
    python generate_dataset_v3.py --seed 7 --out dataset/train_v3.json
"""
import os
import sys

# 把仓库根加入 sys.path,便于以包形式导入 sql_main.dataset_v3
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from sql_main.dataset_v3.main import main  # noqa: E402

if __name__ == "__main__":
    main()
