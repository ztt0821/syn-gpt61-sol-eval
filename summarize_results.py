#!/usr/bin/env python3
"""
随时汇总 results/ 目录下已完成的所有评分结果，生成：
1. summary_all.csv           : 每个 (模型, 噪声条件) 的完整维度得分明细
2. summary_pivot_overall.xlsx: 模型 × 噪声条件的 Overall 透视总表（方便直接画图和填论文表）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总 SYN 重新评估结果")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="指定结果子目录（默认自动寻找 results/ 下最新目录）",
    )
    args = parser.parse_args()

    if args.results_dir is not None:
        target = args.results_dir
    else:
        if not RESULTS_ROOT.exists():
            raise FileNotFoundError("尚未生成 results/ 目录，请先运行 run_eval.py。")
        subdirs = sorted(
            [p for p in RESULTS_ROOT.iterdir() if p.is_dir() and not p.name.startswith("_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not subdirs:
            raise FileNotFoundError("results/ 下没有结果目录，请先运行 run_eval.py。")
        target = subdirs[0]

    rating_files = sorted(target.rglob("*_rating.json"))
    if not rating_files:
        print(f"在 {target} 下未找到任何 *_rating.json 文件。")
        return

    rows = []
    for rpath in rating_files:
        rel = rpath.relative_to(target)
        if len(rel.parts) < 3 or rel.parts[0].startswith("_"):
            continue
        model, cond = rel.parts[0], rel.parts[1]
        data = json.loads(rpath.read_text(encoding="utf-8"))
        coarse = data.get("coarse_valid", {})
        rec = {
            "model": model,
            "condition": cond,
            "file": rpath.name,
            "Overall": pd.to_numeric(coarse.get("Overall"), errors="coerce"),
            "Perception": pd.to_numeric(coarse.get("Perception"), errors="coerce"),
            "Reasoning": pd.to_numeric(coarse.get("Reasoning"), errors="coerce"),
        }
        for dim in ("CP", "FP-S", "FP-C", "HL", "LR", "AR", "RR", "CSR", "TR"):
            rec[dim] = pd.to_numeric(coarse.get(dim), errors="coerce")
        rows.append(rec)

    df = pd.DataFrame(rows).sort_values(["model", "condition", "file"])
    csv_out = target / "summary_all.csv"
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    # 生成 模型 × 条件 的 Overall 透视表（若有多个 ratio 取均值或最后一个，推荐只汇总 0.9）
    pivot = df.pivot_table(index="model", columns="condition", values="Overall", aggfunc="mean")
    if "origin" in pivot.columns:
        cols = ["origin"] + [c for c in pivot.columns if c != "origin"]
        pivot = pivot[cols]
    xlsx_out = target / "summary_pivot_overall.xlsx"
    pivot.to_excel(xlsx_out)

    print(f"已汇总 {len(df)} 个已完成文件的评分结果：")
    print(f"  - 明细表 : {csv_out}")
    print(f"  - 透视表 : {xlsx_out}")


if __name__ == "__main__":
    main()
