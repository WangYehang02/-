#!/bin/bash
cd /home/yehang/FMGAD && mkdir -p logs
for ds in weibo reddit disney books enron; do
  echo "===== FMGAD $ds seed=42 ====="
  conda run -n fmgad python main_train.py --config configs/${ds}.yaml --device 0 --seed 42 --result-file logs/${ds}_result.json 2>&1 | tee logs/${ds}.log
done
