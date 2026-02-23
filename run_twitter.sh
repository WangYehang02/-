#!/bin/bash
# 在 Twitter 数据集上运行 FMGAD
set -e
FMGAD="$(cd "$(dirname "$0")" && pwd)"
cd "$FMGAD"

echo "=== FMGAD on Twitter dataset ===" | tee twitter_run.log
echo "开始时间: $(date -Iseconds)" | tee -a twitter_run.log

python main_train.py \
    --config configs/twitter.yaml \
    --device 0 \
    --result-file reports/run_results/result_twitter.json \
    2>&1 | tee -a twitter_run.log

echo "结束时间: $(date -Iseconds)" | tee -a twitter_run.log
echo "结果已保存到: reports/run_results/result_twitter.json" | tee -a twitter_run.log
