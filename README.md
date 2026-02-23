# FMGAD

单文件夹可运行，**不依赖外部 DiffGAD 目录**。所有依赖（GraphAE、Flow Matching、configs）已内置于本仓库。

## 目录结构

- `configs/` — 数据集 yaml 配置（weibo, yelpchi, twibot20 等）
- `datasets/` — 可选，放置 YelpChi.mat、Twibot-20/、data/dgraphfin.npz 等
- `data/` — 可选，放置 dgraphfin.npz 等
- `flow_matching_model.py`、`FMloss.py` — Flow Matching 模型与损失
- `main_train.py` — 训练入口
- `run_all_datasets.py` — 多数据集批量运行

## 运行方式

```bash
# 进入 FMGAD 目录
cd FMGAD

# 单数据集（默认 weibo）
python main_train.py --config configs/weibo.yaml --device 0

# 指定配置与结果文件
python main_train.py --config configs/twibot20.yaml --device 0 --result-file reports/run_results/result_twibot20.json

# 多数据集批量跑（多卡）
python run_all_datasets.py --gpus 0,1,2,3

# 或使用脚本
bash run_six_datasets.sh
bash run_twitter.sh
```

## 数据放置

- **PyGOD 数据集**（weibo, reddit, books 等）：自动从 `~/.pygod/data/` 或网络加载
- **YelpChi**：将 `YelpChi.mat` 放在 `FMGAD/` 或 `FMGAD/datasets/` 或 `FMGAD/datasets/YelpChi/`
- **TwiBot-20**：将 `train.json`/`test.json`/`dev.json` 放在 `FMGAD/datasets/Twibot-20/`
- **dgraphfin**：将 `dgraphfin.npz` 放在 `FMGAD/data/`
