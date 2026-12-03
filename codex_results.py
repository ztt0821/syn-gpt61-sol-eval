"""Write validated Codex session scores alongside the original predictions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from eval_common import compute_dimension_rating, sanitize_model_tag


_UNAVAILABLE = {"inference_failed", "missing_prediction"}
_OPEN_TYPES = ("borderline_open", "strict_open")


def _valid_gpt_result(status, score):
    if status == "ok":
        return type(score) is int and 0 <= score <= 5
    return status in _UNAVAILABLE and score is None


def unified_summary(records: list[dict], *, include_closed_gpt=False) -> dict:
    """Summarize each metric over its own population; fractions range from 0 to 1."""
    closed, opened = [], []
    for rec in records:
        kind, status, score = rec["question_type"], rec["score_status"], rec["score"]
        if kind == "closed":
            if not rec.get("closed_subtype"):
                raise ValueError(f"Missing closed subtype for row {rec['row_id']}")
            if status in _UNAVAILABLE:
                valid = score is None or (type(score) is int and score == 0)
            else:
                valid = (status in {"correct", "incorrect", "unparsed"} and
                         type(score) is int and score == int(status == "correct"))
            if include_closed_gpt:
                gpt_status = rec.get("closed_gpt_status")
                gpt_score = rec.get("closed_gpt_score")
                if (not _valid_gpt_result(gpt_status, gpt_score) or
                        gpt_status != (status if status in _UNAVAILABLE else "ok")):
                    raise ValueError(f"Invalid closed GPT result for row {rec['row_id']}: {gpt_score!r}, {gpt_status!r}")
            closed.append(rec)
        elif kind in _OPEN_TYPES:
            valid = _valid_gpt_result(status, score)
            opened.append(rec)
        else:
            raise ValueError(f"Unknown question type for row {rec['row_id']}: {kind!r}")
        if not valid:
            raise ValueError(f"Invalid {kind} result for row {rec['row_id']}: {score!r}, {status!r}")

    def closed_stats(group):
        counts = Counter(r["score_status"] for r in group)
        n = len(group)
        unparsed = n - counts["correct"] - counts["incorrect"]
        return {
            "denominator": n, "correct": counts["correct"], "incorrect": counts["incorrect"],
            "unparsed": unparsed, "parse_miss": counts["unparsed"],
            "missing_prediction": counts["missing_prediction"], "inference_failed": counts["inference_failed"],
            "acc": counts["correct"] / n if n else None, "unparsed_rate": unparsed / n if n else None,
        }

    def gpt_stats(group, status_key="score_status", score_key="score"):
        counts = Counter(r[status_key] for r in group)
        total = sum(r[score_key] for r in group if r[status_key] == "ok")
        scored = counts["ok"]
        return {
            "rows": len(group), "scored": scored, "score_sum": total,
            "missing_prediction": counts["missing_prediction"], "inference_failed": counts["inference_failed"],
            "mean_valid": total / scored if scored else None,
        }

    subtypes = sorted({r["closed_subtype"] for r in closed})
    summary = {
        "closed": {"overall": closed_stats(closed), "by_subtype": {
            t: closed_stats([r for r in closed if r["closed_subtype"] == t]) for t in subtypes
        }},
        "open": {"overall": gpt_stats(opened), "by_type": {
            t: gpt_stats([r for r in opened if r["question_type"] == t]) for t in _OPEN_TYPES
        }},
    }
    if include_closed_gpt:
        summary["closed_gpt"] = {
            "overall": gpt_stats(closed, "closed_gpt_status", "closed_gpt_score"),
            "by_subtype": {
                t: gpt_stats([r for r in closed if r["closed_subtype"] == t], "closed_gpt_status", "closed_gpt_score")
                for t in subtypes
            },
        }
    return summary


def write_results(
    source_path: Path,
    output_dir: Path,
    judge_model: str,
    records: list[dict],
    partial: bool,
    *,
    prompt_mode: str = "syn_0_3",
    batch_size: int | None = None,
) -> list[Path]:
    """Export one source workbook. output_dir is its model/condition directory."""
    if not records or not judge_model.strip():
        raise ValueError("Export requires at least one row and a judge model.")
    scales = {"syn_0_3": 3, "real_0_5": 5, "unified_0_5": 5, "unified_all_0_5": 5}
    if prompt_mode not in scales:
        raise ValueError(f"Unknown prompt mode: {prompt_mode!r}")
    maximum = scales[prompt_mode]
    dual = prompt_mode == "unified_all_0_5"
    unified = dual or prompt_mode == "unified_0_5"
    source = pd.read_excel(source_path, dtype={"index": str}, keep_default_na=False)
    source_ids = source["index"].astype(str)
    if source_ids.duplicated().any() or source_ids.str.strip().eq("").any():
        raise ValueError("Source workbook contains duplicate or empty row IDs.")

    by_id = {}
    for rec in records:
        row_id = rec["row_id"]
        if not isinstance(row_id, str) or row_id in by_id:
            raise ValueError(f"Invalid or duplicate row ID: {row_id!r}")
        if not unified:
            score, status = rec["score"], rec["score_status"]
            if status == "ok":
                if type(score) is not int or not 0 <= score <= maximum:
                    raise ValueError(f"Expected an integer score from 0 to {maximum} for row {row_id}")
            elif score is not None or status not in _UNAVAILABLE:
                raise ValueError(f"Unresolved score or status for row {row_id}: {score!r}, {status!r}")
        by_id[row_id] = rec

    expected = set(source_ids)
    if by_id.keys() - expected:
        raise ValueError("Scores contain IDs outside the source workbook.")
    if not partial and by_id.keys() != expected:
        raise ValueError(f"Full export still needs {len(expected - by_id.keys())} rows.")

    table = source.loc[source_ids.isin(by_id)].copy()
    ordered = [by_id[row_id] for row_id in table["index"]]
    if unified:
        report = {"prompt_mode": prompt_mode, "judge_model": judge_model, "sample": partial,
                  **unified_summary(ordered, include_closed_gpt=dual)}
        is_closed = [rec["question_type"] == "closed" for rec in ordered]
        for key in ("question_type", "closed_subtype", "annotation_status", "canonical_answer", "canonical_unit"):
            table[key] = [rec.get(key) for rec in ordered]
        table["keypoints"] = [json.dumps(rec.get("keypoints", []), ensure_ascii=False) for rec in ordered]
        closed_metric = "closed_acc,closed_gpt_score" if dual else "closed_acc"
        table["metric"] = [closed_metric if closed else "gpt_score" for closed in is_closed]
        table["closed_acc"] = [int(rec["score_status"] == "correct") if closed else None
                               for rec, closed in zip(ordered, is_closed)]
        table["closed_outcome"] = [("unparsed" if rec["score_status"] in _UNAVAILABLE else rec["score_status"])
                                   if closed else None for rec, closed in zip(ordered, is_closed)]
        table["gpt_score"] = [None if closed else rec["score"] for rec, closed in zip(ordered, is_closed)]
        if dual:
            for key in ("closed_gpt_score", "closed_gpt_status", "closed_gpt_raw_response"):
                table[key] = [rec.get(key) if closed else None for rec, closed in zip(ordered, is_closed)]
            if batch_size is not None:
                table["batch_size"] = batch_size
                report["batch_size"] = batch_size
    else:
        table["score"] = [rec["score"] for rec in ordered]
        if prompt_mode == "syn_0_3":
            table["score"] = table["score"].fillna(-1).astype(int)
    table["score_status"] = [rec["score_status"] for rec in ordered]
    table["raw_response"] = [rec.get("raw_response", "") for rec in ordered]
    if unified and not dual:
        table["judge_model"] = [None if closed else judge_model for closed in is_closed]
    else:
        table["judge_model"] = judge_model
    table["prompt_mode"] = prompt_mode

    stem = f"{source_path.stem}_{sanitize_model_tag(judge_model)}"
    if dual and batch_size is not None:
        stem += f"_batch{batch_size}"
    if partial:
        output_dir = output_dir / "_samples"
        stem += f"_sample_{len(ordered)}"
        if unified:
            ids = json.dumps(table["index"].tolist(), ensure_ascii=False).encode("utf-8")
            stem += "_" + hashlib.sha256(ids).hexdigest()[:12]
    output_dir.mkdir(parents=True, exist_ok=True)
    workbook = output_dir / f"{stem}_score.xlsx"
    outputs = [workbook]
    with TemporaryDirectory(dir=output_dir) as tmp:
        staging = Path(tmp)
        if unified:
            with pd.ExcelWriter(staging / workbook.name, engine="openpyxl") as writer:
                table.to_excel(writer, sheet_name="predictions", index=False, freeze_panes=(1, 1))
                groups = [("closed", "by_subtype"), ("open", "by_type")]
                if dual:
                    groups.append(("closed_gpt", "by_subtype"))
                for name, grouping in groups:
                    stats = {"overall": report[name]["overall"], **report[name][grouping]}
                    pd.DataFrame.from_dict(stats, orient="index").to_excel(
                        writer, sheet_name=f"{name}_summary", index_label="group", freeze_panes=(1, 1)
                    )
        else:
            table.to_excel(staging / workbook.name, index=False, engine="openpyxl")
        if unified or not partial:
            rating = output_dir / f"{stem}_rating.json"
            if not unified:
                report = compute_dimension_rating(table)
            (staging / "rating.tmp").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            outputs.append(rating)
        (staging / workbook.name).replace(workbook)
        if unified or not partial:
            (staging / "rating.tmp").replace(rating)
    return outputs
