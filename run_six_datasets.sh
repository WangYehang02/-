#!/bin/bash
# 在 FMGAD 目录下运行 6 个数据集（weibo, books, reddit, yelpchi, disney, enron）
# 用法: bash FMGAD/run_six_datasets.sh  或  cd FMGAD && bash run_six_datasets.sh
# 多卡: bash FMGAD/run_six_datasets.sh 0,1,2,3

set -e
FMGAD="$(cd "$(dirname "$0")" && pwd)"
cd "$FMGAD"
echo "=== FMGAD 六数据集运行 ==="
echo "开始时间: $(date -Iseconds)"
echo ""

if [ -n "$1" ]; then
  python run_all_datasets.py --gpus "$1" --skip "dgraph,dgraphfin,twibot20"
else
  python run_all_datasets.py --skip "dgraph,dgraphfin,twibot20"
fi

echo ""
echo "结束时间: $(date -Iseconds)"
echo "报告见: reports/run_*.md 与 run_*.json"
