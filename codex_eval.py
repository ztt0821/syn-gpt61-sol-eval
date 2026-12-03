#!/usr/bin/env python3
"""Prepare and accept rubric-based judgments made in an active Codex session."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from closed_accuracy import score_closed
from codex_results import unified_summary, write_results
from judge_input import (build_single_user_prompt, build_batch_system_prompt,
                         build_batch_user_prompt, get_annotation, load_annotations, read_system_prompt)
from eval_common import DATA_DIR, PROMPTS_DIR, RESULTS_ROOT, discover_tasks, is_failed_inference, sanitize_model_tag

DEFAULT_SOURCE = "Chat-UniVi-7B/gaussian_blur"
DEFAULT_BATCH_SIZES = {"syn_0_3": 1, "real_0_5": 5, "unified_0_5": 5, "unified_all_0_5": 10}
ANNOTATED_MODES = {"unified_0_5", "unified_all_0_5"}

def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolve_source(name):
    path = (DATA_DIR / name).resolve()
    if not path.is_relative_to(DATA_DIR.resolve()):
        raise ValueError("Select a source inside data/syn_predictions.")
    if path.is_dir():
        files = sorted(path.glob("*.xlsx"))
        if len(files) != 1:
            raise ValueError(f"Select a single workbook inside {name} ({len(files)} found).")
        path = files[0]
    if not path.is_file() or path.suffix != ".xlsx":
        raise ValueError(f"Source workbook not found: {path}")
    return path


def plan_rows(frame, source, judge, mode, rubric, batch_size, annotations):
    """Form groups from the original valid source order before consulting any scores."""
    policy = digest(["syn-original-input-v1", judge, mode, rubric, batch_size])
    records = []
    jobs = []
    for row in frame.to_dict("records"):
        rid = str(row["index"])
        record = {"row_id": rid, "score": None}
        records.append(record)
        annotated = mode in ANNOTATED_MODES
        closed = False
        if annotated:
            annotation = get_annotation(row, annotations)
            for field in ("question_type", "closed_subtype", "annotation_status",
                          "canonical_answer", "canonical_unit", "keypoints"):
                record[field] = annotation[field]
            closed = annotation["question_type"] == "closed"

        prediction = row["prediction"]
        missing = pd.isna(prediction)
        text = "" if missing else str(prediction).strip()
        if missing or (mode != "syn_0_3" and (not text or is_failed_inference(text))):
            status = "inference_failed" if text else "missing_prediction"
            record["score_status"] = status
            if closed:
                record["score"] = 0
                if mode == "unified_all_0_5":
                    record.update(closed_gpt_score=None, closed_gpt_status=status)
            continue
        if closed:
            record["score"], record["score_status"] = score_closed(annotation, text)
            if mode != "unified_all_0_5":
                continue

        item = {"row_id": rid, **{k: str(row[k]) for k in ("question", "answer", "prediction")}}
        if annotated:
            item.update(question_type=record["question_type"], keypoints=record["keypoints"])
        if mode == "real_0_5":
            item = {k: v.strip() for k, v in item.items()}
        jobs.append((digest([policy, source, item]), item))

    def groups():
        for start in range(0, len(jobs), batch_size):
            pending = dict(jobs[start:start + batch_size])
            yield pending, make_batch(pending, judge, mode, rubric)

    return records, groups()


def read_planned_source(path, judge, mode, rubric, batch_size, annotations, limit=None):
    columns = {"index", "question", "answer", "prediction"}
    if mode in ANNOTATED_MODES:
        columns.add("video")
        frame = pd.read_excel(path, dtype={col: str for col in columns}, keep_default_na=False)
    else:
        frame = pd.read_excel(path, dtype={"index": str})
    if not columns <= set(frame.columns):
        raise ValueError(f"Missing source columns: {sorted(columns - set(frame.columns))}")
    if frame.empty or frame["index"].duplicated().any() or frame["index"].isna().any() or frame["index"].str.strip().eq("").any():
        raise ValueError("Expected a nonempty workbook with unique, nonempty IDs.")
    source = path.relative_to(DATA_DIR.resolve()).as_posix()
    partial = (limit is not None and limit < len(frame)) or (annotations is not None and len(frame) < len(annotations))
    records, batches = plan_rows(frame.iloc[:limit], source, judge, mode, rubric, batch_size, annotations)
    return source, partial, records, batches


def apply_decision(records_by_id, request, scores):
    for rid, score in scores.items():
        record = records_by_id[rid]
        if record.get("question_type") == "closed" and request["prompt_mode"] == "unified_all_0_5":
            record.update(closed_gpt_score=score, closed_gpt_status="ok", closed_gpt_raw_response=str(score))
        else:
            record.update(score=score, score_status="ok", raw_response=str(score))


def decode_scores(raw, request):
    def reject_duplicate_keys(pairs):
        obj = dict(pairs)
        if len(pairs) != len(obj):
            raise ValueError("Duplicate keys in judge response.")
        return obj

    value = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    ids = request["ids"]
    if len(ids) == 1:
        scores = {ids[0]: value}
    elif isinstance(value, dict) and set(value) == {"scores"}:
        scores = value["scores"]
    else:
        raise ValueError("Expected a JSON object with a scores mapping.")
    if not isinstance(scores, dict) or scores.keys() != set(ids):
        raise ValueError("The response must cover exactly the displayed IDs.")
    maximum = 3 if request["prompt_mode"] == "syn_0_3" else 5
    if any(type(score) is not int or not 0 <= score <= maximum for score in scores.values()):
        raise ValueError(f"Expected an integer from 0 to {maximum} for each item.")
    return scores


def open_state(directory):
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "decisions.sqlite3", timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS decisions (k TEXT PRIMARY KEY, value TEXT NOT NULL)")
    return db


def cached_scores(db, pending, request):
    # The production Codex cache stores the bare ID-to-score mapping by exact request hash.
    stored = db.execute("SELECT value FROM decisions WHERE k=?", (request["batch_id"],)).fetchone()
    if stored is not None:
        scores = json.loads(stored[0])
        if not isinstance(scores, dict) or scores.keys() != set(request["ids"]):
            raise ValueError("Stored scores do not match this batch.")
        raw = scores[request["ids"][0]] if len(scores) == 1 else {"scores": scores}
        return decode_scores(json.dumps(raw), request)
    # Historical single-item modes used the individual item key.
    if request["prompt_mode"] != "unified_all_0_5" and len(pending) == 1:
        key = next(iter(pending))
        stored = db.execute("SELECT value FROM decisions WHERE k=?", (key,)).fetchone()
        if stored is not None:
            return decode_scores(stored[0], request)
    return None


def make_batch(pending, judge, mode, rubric):
    items = list(pending.values())
    maximum = 3 if mode == "syn_0_3" else 5
    if len(items) == 1:
        item = items[0]
        user = build_single_user_prompt(item["question"], item["answer"], item["prediction"], mode,
                                        question_type=item.get("question_type"), keypoints=item.get("keypoints"))
        system = rubric
    else:
        system = build_batch_system_prompt(rubric, maximum)
        user = build_batch_user_prompt(items, mode)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return {"stage": "score", "judge_model": judge, "prompt_mode": mode,
            "batch_id": digest([list(pending), messages]), "ids": [i["row_id"] for i in items],
            "messages": messages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Workbook or unambiguous model/condition under data/syn_predictions")
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "gpt-6.1-sol"), help="Actual model of the scoring Codex session")
    parser.add_argument("--dry-run", action="store_true", help="List selected workbooks without judging")
    parser.add_argument("--models", help="Model names for --dry-run, separated by commas")
    parser.add_argument("--ratios", choices=("0.3", "0.6", "0.9", "all"), help="Ratios for --dry-run (default 0.9)")
    parser.add_argument("--limit", "--smoke-test", type=int, help="Use the first N source rows")
    parser.add_argument("--prompt-mode", choices=tuple(DEFAULT_BATCH_SIZES), default=os.getenv("PROMPT_MODE", "unified_all_0_5"),
                        help="Default: GPT Score on all valid predictions, plus deterministic closed Acc.")
    parser.add_argument("--batch-size", type=int, default=os.getenv("BATCH_SIZE"), help="Default is 10 for unified_all_0_5, 1 for syn_0_3, and 5 otherwise.")
    parser.add_argument("--batch-id", help="ID of the request whose raw judge response is submitted")
    parser.add_argument("--submit", type=Path, help="Accept this JSON response, then print the next batch or exported files")
    args = parser.parse_args()
    if args.prompt_mode not in DEFAULT_BATCH_SIZES:
        parser.error("Unsupported prompt mode.")
    if args.dry_run:
        model_names = args.models if args.models is not None else ("" if args.source else os.getenv("MODELS", ""))
        models = [m.strip() for m in model_names.split(",") if m.strip()] or None
        if args.source and models:
            parser.error("Select an explicit --source or use --models.")
        paths = [resolve_source(args.source)] if args.source else discover_tasks(models, args.ratios or os.getenv("RUN_RATIOS", "0.9"))
        print(json.dumps({"count": len(paths), "sources": [p.relative_to(DATA_DIR).as_posix() for p in paths]}, indent=2))
        return
    if args.models or args.ratios:
        parser.error("Use --dry-run to list matching workbooks, then --source to score a workbook.")
    judge = args.judge_model.strip()
    if not judge or sanitize_model_tag(judge) != judge or judge in {".", ".."}:
        parser.error("Provide an exact model ID containing letters, digits, dots, hyphens or underscores.")
    if bool(args.submit) != bool(args.batch_id):
        parser.error("--submit and --batch-id must be supplied together.")
    if args.batch_size is None:
        args.batch_size = DEFAULT_BATCH_SIZES[args.prompt_mode]
    if args.prompt_mode == "syn_0_3" and args.batch_size != 1:
        parser.error("Original SYN scores one question per request. Use --batch-size 1.")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive.")
    default_source = "Qwen3-VL-8B-Instruct/gaussian_blur" if args.prompt_mode in ANNOTATED_MODES else DEFAULT_SOURCE
    path = resolve_source(args.source or default_source)
    rubric = read_system_prompt(PROMPTS_DIR, args.prompt_mode)
    annotations = load_annotations() if args.prompt_mode in ANNOTATED_MODES else None
    source, partial, records, batches = read_planned_source(
        path, judge, args.prompt_mode, rubric, args.batch_size, annotations, args.limit,
    )
    records_by_id = {record["row_id"]: record for record in records}
    db = open_state(RESULTS_ROOT / "_codex_state")
    next_request = None
    submitted = False
    try:
        with db:
            if args.submit:
                db.execute("BEGIN IMMEDIATE")
            for pending, request in batches:
                scores = cached_scores(db, pending, request)
                if scores is None:
                    if args.submit and not submitted:
                        if args.batch_id != request["batch_id"]:
                            raise ValueError("Batch changed. Submit the batch_id for the current request.")
                        scores = decode_scores(args.submit.read_text(encoding="utf-8"), request)
                        db.execute("INSERT INTO decisions(k,value) VALUES(?,?)",
                                   (request["batch_id"], json.dumps(scores)))
                        submitted = True
                    else:
                        next_request = request
                        break
                apply_decision(records_by_id, request, scores)
            if args.submit and not submitted:
                raise ValueError("Already complete. Omit --submit to export again.")
    finally:
        db.close()
    if next_request is not None:
        result = next_request
    else:
        dual = args.prompt_mode == "unified_all_0_5"
        run_name = f"codex_syn_direct_{args.prompt_mode}_{judge}"
        if dual:
            run_name += f"_b{args.batch_size}"
        output_dir = RESULTS_ROOT / run_name / Path(source).parent
        outputs = write_results(path, output_dir, judge, records, partial, prompt_mode=args.prompt_mode,
                                batch_size=args.batch_size)
        result = {"stage": "complete", "judge_model": judge, "prompt_mode": args.prompt_mode, "rows": len(records),
                  "sample": partial, "files": [str(p) for p in outputs]}
        if args.prompt_mode in ANNOTATED_MODES:
            result.update(unified_summary(records, include_closed_gpt=dual))
            if dual:
                result["batch_size"] = args.batch_size
        else:
            scores = [rec["score"] for rec in records if rec["score"] is not None]
            result.update(scored=len(scores), mean_valid=sum(scores) / len(scores) if scores else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cli():
    try:
        main()
    except (ValueError, OSError, sqlite3.Error) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    cli()
