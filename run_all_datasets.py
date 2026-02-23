#!/usr/bin/env python3
"""
在所有数据集上完整跑一遍 FMGADself，记录训练时长与指标。
支持：自动检测空闲 GPU、多卡并行（每个数据集占一张卡）、或单卡顺序跑。

用法示例：
  # 自动检测空闲 GPU，多卡并行跑所有数据集（默认跳过 dgraph/dgraphfin）
  cd /path/to/parent && python FMGAD/run_all_datasets.py

  # 指定 GPU 多卡并行
  python FMGADself/run_all_datasets.py --gpus 0,1,2,3

  # 单卡顺序跑（便于调试）
  python FMGADself/run_all_datasets.py --gpus 0 --sequential

  # 不跳过任何数据集（含 dgraph/dgraphfin）
  python FMGADself/run_all_datasets.py --skip ""
"""
import os
import re
import sys
import json
import time
import argparse
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime


# 本仓库单文件夹可运行：FMGAD 目录即 run_all_datasets.py 所在目录
FMGAD_DIR = Path(__file__).resolve().parent
CONFIG_DIR = FMGAD_DIR / "configs"
MAIN_SCRIPT = FMGAD_DIR / "main_train.py"


def get_idle_gpus(min_free_mb: int = 4000, max_gpus: int = 8):
    """通过 nvidia-smi 获取空闲 GPU 列表（按剩余显存从高到低）。"""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return [0]
        gpus = []
        for line in out.stdout.strip().split("\n"):
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2:
                idx = int(parts[0])
                try:
                    free_mb = int(parts[1])
                except ValueError:
                    free_mb = 0
                if free_mb >= min_free_mb:
                    gpus.append((idx, free_mb))
        gpus.sort(key=lambda x: -x[1])
        indices = [x[0] for x in gpus[:max_gpus]]
        return indices if indices else [0]
    except Exception:
        return [0]


def list_configs(config_dir: Path):
    """列出所有 yaml 配置，返回 [(config_path, dataset_name), ...]。"""
    if not config_dir.exists():
        return []
    import yaml
    configs = []
    for f in sorted(config_dir.glob("*.yaml")):
        try:
            cfg = yaml.safe_load(open(f, "r"))
            dset = cfg.get("dataset", f.stem)
            configs.append((str(f), dset))
        except Exception:
            configs.append((str(f), f.stem))
    return configs


def run_one_dataset(config_path: str, dataset_name: str, gpu_id: int, result_dir: Path, timeout: int):
    """在指定 GPU 上跑一个数据集，返回 (dataset_name, time_sec, metrics_dict, stderr)。"""
    result_file = result_dir / f"result_{dataset_name}.json"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = [
        sys.executable,
        "main_train.py",
        "--config", os.path.abspath(config_path) if not os.path.isabs(config_path) else config_path,
        "--device", "0",
        "--result-file", str(result_file),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(FMGAD_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        elapsed = float(timeout)
        proc = None
    except Exception as e:
        return (dataset_name, 0.0, None, str(e))

    stderr = (proc.stderr or "") if proc else ""
    if proc and proc.returncode != 0:
        return (dataset_name, elapsed, None, stderr or f"exit code {proc.returncode}")

    # 优先从 result_file 读指标
    metrics = None
    if result_file.exists():
        try:
            with open(result_file) as f:
                data = json.load(f)
            metrics = {
                "auc_mean": data.get("auc_mean"),
                "auc_std": data.get("auc_std"),
                "ap_mean": data.get("ap_mean"),
                "ap_std": data.get("ap_std"),
                "rec_mean": data.get("rec_mean"),
                "rec_std": data.get("rec_std"),
                "auprc_mean": data.get("auprc_mean"),
                "auprc_std": data.get("auprc_std"),
            }
            if "time_sec" in data:
                elapsed = data["time_sec"]
        except Exception:
            pass

    if metrics is None:
        # 回退：从 stdout 解析 Final AUC 行
        stdout = (proc.stdout or "") if proc else ""
        metrics = parse_final_line(stdout)

    return (dataset_name, elapsed, metrics, stderr)


def parse_final_line(stdout: str):
    """从 main_train 的 Final AUC/AP/Recall/AUPRC 行解析指标。"""
    # Final AUC: 0.8976±0.0000 (0.8976)\t Final AP: ...
    m = re.search(
        r"Final AUC:\s*([\d.]+)\s*±\s*([\d.]+)\s*\(([\d.]+)\)\s*"
        r"Final AP:\s*([\d.]+)\s*±\s*([\d.]+)\s*\(([\d.]+)\)\s*"
        r"Final Recall:\s*([\d.]+)\s*±\s*([\d.]+)\s*\(([\d.]+)\)\s*"
        r"Final AUPRC:\s*([\d.]+)\s*±\s*([\d.]+)\s*\(([\d.]+)\)",
        stdout,
    )
    if not m:
        return None
    return {
        "auc_mean": float(m.group(1)),
        "auc_std": float(m.group(2)),
        "ap_mean": float(m.group(4)),
        "ap_std": float(m.group(5)),
        "rec_mean": float(m.group(7)),
        "rec_std": float(m.group(8)),
        "auprc_mean": float(m.group(10)),
        "auprc_std": float(m.group(11)),
    }


def main():
    (FMGAD_DIR / "reports").mkdir(parents=True, exist_ok=True)
    with open(FMGAD_DIR / "reports" / "run_started.txt", "w") as f:
        f.write(datetime.now().isoformat() + "\n")
    parser = argparse.ArgumentParser(description="FMGADself 全数据集运行，多卡并行，记录时长与指标")
    sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, "reconfigure") else None
    sys.stderr.reconfigure(line_buffering=True) if hasattr(sys.stderr, "reconfigure") else None
    parser.add_argument("--gpus", type=str, default=None, help="逗号分隔的 GPU 列表，如 0,1,2；不填则自动检测空闲卡")
    parser.add_argument("--config-dir", type=str, default=None, help="配置目录，默认本仓库 configs/")
    parser.add_argument("--sequential", action="store_true", help="单卡顺序跑（只用第一张卡）")
    parser.add_argument("--timeout", type=int, default=7200, help="单数据集超时秒数，默认 2 小时")
    parser.add_argument("--output", type=str, default=None, help="报告输出路径，默认 FMGAD/reports/run_YYYYMMDD_HHMMSS.md")
    parser.add_argument("--skip", type=str, default="dgraph,dgraphfin", help="逗号分隔要跳过的数据集名，默认跳过 dgraph,dgraphfin（易 OOM/下载）")
    args = parser.parse_args()

    config_dir = Path(args.config_dir) if args.config_dir else CONFIG_DIR
    configs = list_configs(config_dir)
    skip_set = {x.strip() for x in args.skip.split(",") if x.strip()}
    configs = [(p, d) for p, d in configs if d not in skip_set]
    if not configs:
        print("No configs found in", config_dir)
        return

    if args.gpus:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    else:
        gpu_ids = get_idle_gpus(min_free_mb=4000)
    print("Using GPUs:", gpu_ids, flush=True)
    print("Datasets to run:", [d for _, d in configs], flush=True)

    result_dir = FMGAD_DIR / "reports" / "run_results"
    result_dir.mkdir(parents=True, exist_ok=True)

    if args.sequential:
        results = []
        for i, (config_path, dataset_name) in enumerate(configs):
            gpu = gpu_ids[0]
            print(f"[{i+1}/{len(configs)}] Running {dataset_name} on GPU {gpu} ...", flush=True)
            r = run_one_dataset(config_path, dataset_name, gpu, result_dir, args.timeout)
            results.append(r)
            if r[2]:
                print(f"  -> AUC {r[2].get('auc_mean', 0):.4f}, time {r[1]:.0f}s", flush=True)
            else:
                print(f"  -> FAILED: {r[3][:200]}", flush=True)
    else:
        results = [None] * len(configs)
        with ThreadPoolExecutor(max_workers=len(configs)) as ex:
            futures = {}
            for i, (config_path, dataset_name) in enumerate(configs):
                gpu = gpu_ids[i % len(gpu_ids)]
                fut = ex.submit(run_one_dataset, config_path, dataset_name, gpu, result_dir, args.timeout)
                futures[fut] = (i, dataset_name, gpu)
            for fut in as_completed(futures):
                i, dataset_name, gpu = futures[fut]
                try:
                    r = fut.result()
                    results[i] = r
                    if r[2]:
                        print(f"[{dataset_name}] GPU {gpu} done -> AUC {r[2].get('auc_mean', 0):.4f}, {r[1]:.0f}s", flush=True)
                    else:
                        print(f"[{dataset_name}] GPU {gpu} FAILED: {r[3][:150]}", flush=True)
                except Exception as e:
                    results[i] = (dataset_name, 0.0, None, str(e))
                    print(f"[{dataset_name}] GPU {gpu} exception: {e}", flush=True)

    # 写报告
    report_dir = FMGAD_DIR / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(args.output) if args.output else report_dir / f"run_{stamp}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    total_time = 0.0
    project_name = "FMGAD"
    lines = [
        f"# {project_name} 全数据集运行报告",
        "",
        "生成时间: " + datetime.now().isoformat(),
        "",
        "## 运行配置",
        "- GPUs: " + str(gpu_ids),
        "- 并行: " + ("否（顺序）" if args.sequential else "是（多卡）"),
        "- 数据集数: " + str(len(configs)),
        "",
        "## 结果汇总",
        "",
        "| 数据集 | 训练时长(s) | AUC (mean±std) | AP (mean±std) | Recall (mean±std) | AUPRC (mean±std) | 状态 |",
        "|--------|------------|-----------------|---------------|-------------------|------------------|------|",
    ]
    for (_, dset_name), r in zip(configs, results):
        if r is None:
            lines.append(f"| {dset_name} | - | - | - | - | - | 未运行 |")
            continue
        _, time_sec, metrics, err = r
        total_time += time_sec
        if metrics:
            auc = f"{metrics['auc_mean']:.4f}±{metrics['auc_std']:.4f}"
            ap = f"{metrics['ap_mean']:.4f}±{metrics['ap_std']:.4f}"
            rec = f"{metrics['rec_mean']:.4f}±{metrics['rec_std']:.4f}"
            auprc = f"{metrics['auprc_mean']:.4f}±{metrics['auprc_std']:.4f}"
            lines.append(f"| {dset_name} | {time_sec:.0f} | {auc} | {ap} | {rec} | {auprc} | OK |")
        else:
            lines.append(f"| {dset_name} | {time_sec:.0f} | - | - | - | - | FAIL: {err[:50]} |")

    lines.extend([
        "",
        "## 总训练时长",
        f"- 总墙钟时间（并行则取最大单任务）: 见上方各任务时长",
        f"- 各任务时长之和（顺序则约等于总时间）: **{total_time:.0f} 秒** ({total_time/60:.1f} 分钟)",
        "",
    ])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 同时写一份 JSON 便于后续分析
    json_path = report_path.with_suffix(".json")
    summary = {
        "timestamp": stamp,
        "gpus": gpu_ids,
        "sequential": args.sequential,
        "results": [],
        "total_time_sec": total_time,
    }
    for (_, dset_name), r in zip(configs, results):
        if r is None:
            summary["results"].append({"dataset": dset_name, "time_sec": None, "metrics": None, "error": "not run"})
            continue
        _, time_sec, metrics, err = r
        summary["results"].append({
            "dataset": dset_name,
            "time_sec": time_sec,
            "metrics": metrics,
            "error": err if not metrics else None,
        })
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Report written to:", report_path, flush=True)
    print("JSON summary:", json_path, flush=True)


if __name__ == "__main__":
    main()
