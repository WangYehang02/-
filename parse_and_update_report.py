#!/usr/bin/env python3
"""解析 FMGAD 结果并更新 yehang/reports/DiffGAD_reproduction_report.md"""
import os
import json

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
REPORT_PATH = "/home/yehang/reports/DiffGAD_reproduction_report.md"
DATASETS = ["weibo", "reddit", "disney", "books", "enron"]

def main():
    results = {}
    for ds in DATASETS:
        path = os.path.join(LOG_DIR, f"{ds}_result.json")
        if os.path.exists(path):
            with open(path) as f:
                results[ds] = json.load(f)
        else:
            results[ds] = None

    # 读取现有报告
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    # 检查是否已有 FMGAD 部分
    if "## FMGAD 结果" in content:
        # 替换 FMGAD 表格
        import re
        pattern = r"## FMGAD 结果.*?(?=## |\Z)"
        new_section = "## FMGAD 结果 (seed=42)\n\n"
        new_section += "| 数据集 | AUC (mean±std) | AP | Recall | AUPRC |\n"
        new_section += "|--------|----------------|----|--------|-------|\n"
        auc_vals = []
        for ds in DATASETS:
            r = results.get(ds)
            if r:
                auc_mean = r["auc_mean"] * 100
                auc_std = r["auc_std"] * 100
                new_section += f"| {ds.capitalize()} | {auc_mean:.2f}±{auc_std:.2f} | {r['ap_mean']:.4f} | {r['rec_mean']:.4f} | {r['auprc_mean']:.4f} |\n"
                auc_vals.append(auc_mean)
            else:
                new_section += f"| {ds.capitalize()} | 待运行 | - | - | - |\n"
        if auc_vals:
            avg = sum(auc_vals) / len(auc_vals)
            new_section += f"| **Avg** | **{avg:.2f}** | - | - | - |\n"
        new_section += "\n"
        content = re.sub(pattern, new_section + "\n", content, flags=re.DOTALL)
    else:
        # 在 DiffGAD 表格后插入 FMGAD 部分
        new_section = "\n## FMGAD 结果 (seed=42)\n\n"
        new_section += "| 数据集 | AUC (mean±std) | AP | Recall | AUPRC |\n"
        new_section += "|--------|----------------|----|--------|-------|\n"
        auc_vals = []
        for ds in DATASETS:
            r = results.get(ds)
            if r:
                auc_mean = r["auc_mean"] * 100
                auc_std = r["auc_std"] * 100
                new_section += f"| {ds.capitalize()} | {auc_mean:.2f}±{auc_std:.2f} | {r['ap_mean']:.4f} | {r['rec_mean']:.4f} | {r['auprc_mean']:.4f} |\n"
                auc_vals.append(auc_mean)
            else:
                new_section += f"| {ds.capitalize()} | 待运行 | - | - | - |\n"
        if auc_vals:
            avg = sum(auc_vals) / len(auc_vals)
            new_section += f"| **Avg** | **{avg:.2f}** | - | - | - |\n"
        # 插入到 "## 指标说明" 之前
        content = content.replace("## 指标说明", new_section + "\n## 指标说明")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Report updated: {REPORT_PATH}")

if __name__ == "__main__":
    main()
