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


def unified_row(data, model, condition, filename):
    row = {"model": model, "condition": condition, "file": filename, "judge_model": data["judge_model"]}
    groups_by_type = [("closed", "by_subtype"), ("open", "by_type")]
    if data["prompt_mode"] == "unified_all_0_5":
        groups_by_type.append(("closed_gpt", "by_subtype"))
        row["prompt_mode"] = data["prompt_mode"]
        if "batch_size" in data:
            row["batch_size"] = data["batch_size"]
    for route, key in groups_by_type:
        groups = {"overall": data[route]["overall"], **data[route][key]}
        for group, stats in groups.items():
            row.update({f"{route}_{group}_{stat}": value for stat, value in stats.items()})
    return row


def write_unified_tables(target, rows):
    df = pd.DataFrame(rows).sort_values(["model", "condition", "file"])
    csv_out = target / "summary_all.csv"
    xlsx_out = target / "summary_pivot_overall.xlsx"
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    # Use the pooled QA counts if a condition has more than one completed workbook.
    metrics = {
        "closed_acc": ("closed_overall_correct", "closed_overall_denominator"),
        "closed_unparsed_rate": ("closed_overall_unparsed", "closed_overall_denominator"),
        "open_gpt_score": ("open_overall_score_sum", "open_overall_scored"),
    }
    if "closed_gpt_overall_scored" in df:
        metrics["closed_gpt_score"] = ("closed_gpt_overall_score_sum", "closed_gpt_overall_scored")
    grouping = ["judge_model", "model", "condition"]
    if "batch_size" in df:
        grouping.insert(1, "batch_size")
    with pd.ExcelWriter(xlsx_out, engine="openpyxl") as writer:
        for metric, (numerator, denominator) in metrics.items():
            totals = df.groupby(grouping, dropna=False)[[numerator, denominator]].sum()
            values = totals[numerator].div(totals[denominator].where(totals[denominator] > 0))
            pivot = values.unstack("condition")
            if "origin" in pivot.columns:
                pivot = pivot[["origin", *[c for c in pivot.columns if c != "origin"]]]
            pivot.to_excel(writer, sheet_name=metric)
    print(f"已汇总 {len(df)} 个完整统一评分文件。明细 {csv_out}，透视表 {xlsx_out}")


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

    rows, unified = [], []
    for rpath in rating_files:
        rel = rpath.relative_to(target)
        if len(rel.parts) < 3 or any(part.startswith("_") for part in rel.parts[:-1]):
            continue
        model, cond = rel.parts[0], rel.parts[1]
        data = json.loads(rpath.read_text(encoding="utf-8"))
        if data.get("sample"):
            continue
        if data.get("prompt_mode") in {"unified_0_5", "unified_all_0_5"}:
            unified.append(unified_row(data, model, cond, rpath.name))
            continue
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

    unified_modes = {row.get("prompt_mode", "unified_0_5") for row in unified}
    if (unified and rows) or len(unified_modes) > 1:
        parser.error("该目录包含多个评分方案，请用 --results-dir 选择一个方案的结果子目录。")
    if unified:
        write_unified_tables(target, unified)
        return
    if not rows:
        print(f"在 {target} 下未找到完整结果。")
        return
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
