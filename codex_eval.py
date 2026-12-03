#!/usr/bin/env python3
"""Prepare and accept rubric-based judgments made in an active Codex session."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from closed_accuracy import score_closed
from codex_results import unified_summary, write_results
from judge_input import (build_single_user_prompt, build_batch_system_prompt,
                         build_batch_user_prompt, get_annotation, load_annotations, read_system_prompt)
from run_eval import DATA_DIR, PROMPTS_DIR, RESULTS_ROOT, discover_tasks, is_failed_inference, sanitize_model_tag

DEFAULT_SOURCE = "Chat-UniVi-7B/origin"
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


def prepare(db, frame, source, judge, mode, rubric, batch_size, annotations=None):
    policy = digest(["syn-original-input-v1", judge, mode, rubric, batch_size])
    pending, records = {}, []
    batch_jobs = []
    for row in frame.to_dict("records"):
        rid = str(row["index"])
        record = {"row_id": rid, "score": None}
        records.append(record)
        dual_closed = False
        if mode in ANNOTATED_MODES:
            annotation = get_annotation(row, annotations)
            for field in ("question_type", "closed_subtype", "annotation_status", "canonical_answer",
                          "canonical_unit", "keypoints"):
                record[field] = annotation[field]
            closed = annotation["question_type"] == "closed"
            dual_closed = closed and mode == "unified_all_0_5"
            prediction = str(row["prediction"]).strip()
            if not prediction or is_failed_inference(prediction):
                record["score_status"] = "inference_failed" if prediction else "missing_prediction"
                if closed:
                    record["score"] = 0
                if dual_closed:
                    record.update(closed_gpt_score=None, closed_gpt_status=record["score_status"])
                continue
            if closed:
                record["score"], record["score_status"] = score_closed(annotation, prediction)
                if not dual_closed:
                    continue
        if pd.isna(row["prediction"]):
            record["score_status"] = "missing_prediction"
            continue
        item = {"row_id": rid, **{k: str(row[k]) for k in ("question", "answer", "prediction")}}
        if mode in ANNOTATED_MODES:
            item.update(question_type=record["question_type"], keypoints=record["keypoints"])
        if mode == "real_0_5":
            item = {k: v.strip() for k, v in item.items()}
            if not item["prediction"] or is_failed_inference(item["prediction"]):
                record["score_status"] = "inference_failed" if item["prediction"] else "missing_prediction"
                continue
        key = digest([policy, source, item])
        if mode == "unified_all_0_5":
            batch_jobs.append((key, item, record))
            continue
        stored = db.execute("SELECT value FROM decisions WHERE k=?", (key,)).fetchone()
        if stored is not None:
            record.update(score=int(stored[0]), score_status="ok", raw_response=stored[0])
        elif len(pending) < batch_size:
            pending[key] = item
    # Score each candidate in the context of its original group, including a short final batch.
    # The request ID covers the ordered item keys and both fully rendered messages.
    for start in range(0, len(batch_jobs), batch_size):
        group = batch_jobs[start:start + batch_size]
        items = {key: item for key, item, record in group}
        request_id = make_batch(items, judge, mode, rubric)["batch_id"]
        stored = db.execute("SELECT value FROM decisions WHERE k=?", (request_id,)).fetchone()
        if stored is None:
            return items, records
        scores = json.loads(stored[0])
        for _, item, record in group:
            score = scores[item["row_id"]]
            if record["question_type"] == "closed":
                record.update(closed_gpt_score=score, closed_gpt_status="ok", closed_gpt_raw_response=str(score))
            else:
                record.update(score=score, score_status="ok", raw_response=str(score))
    return pending, records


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


def accept(db, raw, supplied_id, request, pending):
    if supplied_id != request["batch_id"]:
        raise ValueError("Batch changed. Submit the batch_id for the current request.")
    ids = request["ids"]
    value = json.loads(raw)
    scores = {ids[0]: value} if len(ids) == 1 else value.get("scores") if isinstance(value, dict) else None
    if not isinstance(scores, dict) or scores.keys() != set(ids):
        raise ValueError("The response must cover exactly the displayed IDs.")
    maximum = 3 if request["prompt_mode"] == "syn_0_3" else 5
    for score in scores.values():
        if type(score) is not int or not 0 <= score <= maximum:
            raise ValueError(f"Expected an integer from 0 to {maximum}.")
    if request["prompt_mode"] == "unified_all_0_5":
        db.execute("INSERT INTO decisions(k,value) VALUES(?,?)", (request["batch_id"], json.dumps(scores)))
        return
    db.executemany("INSERT INTO decisions(k,value) VALUES(?,?)",
                   [(key, str(scores[item["row_id"]])) for key, item in pending.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Workbook or unambiguous model/condition under data/syn_predictions")
    parser.add_argument("--judge-model", default="gpt-6.1-sol", help="Actual model of the scoring Codex session")
    parser.add_argument("--dry-run", action="store_true", help="List selected workbooks without judging")
    parser.add_argument("--models", help="Model names for --dry-run, separated by commas")
    parser.add_argument("--ratios", choices=("0.3", "0.6", "0.9", "all"), help="Ratios for --dry-run (default 0.9)")
    parser.add_argument("--limit", "--smoke-test", type=int, help="Use the first N source rows")
    parser.add_argument("--prompt-mode", choices=tuple(DEFAULT_BATCH_SIZES), default="unified_all_0_5",
                        help="Default: GPT Score on all valid predictions, plus deterministic closed Acc.")
    parser.add_argument("--batch-size", type=int, help="Default is 10 for unified_all_0_5, 1 for syn_0_3, and 5 otherwise.")
    parser.add_argument("--batch-id", help="ID of the request whose raw judge response is submitted")
    parser.add_argument("--submit", type=Path, help="Accept this JSON response, then print the next batch or exported files")
    args = parser.parse_args()
    if args.dry_run:
        models = [m.strip() for m in args.models.split(",")] if args.models else None
        paths = discover_tasks(models, args.ratios or "0.9")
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
    columns = {"index", "question", "answer", "prediction"}
    annotations = None
    if args.prompt_mode in ANNOTATED_MODES:
        columns.add("video")
        annotations = load_annotations()
        frame = pd.read_excel(path, dtype={col: str for col in columns}, keep_default_na=False)
    else:
        frame = pd.read_excel(path, dtype={"index": str})
    if not columns <= set(frame.columns):
        raise ValueError(f"Missing source columns: {sorted(columns - set(frame.columns))}")
    if frame.empty or frame["index"].duplicated().any() or (frame["index"].isna() | frame["index"].str.strip().eq("")).any():
        raise ValueError("Expected a nonempty workbook with unique, nonempty IDs.")
    partial = args.limit is not None and args.limit < len(frame)
    if annotations is not None and len(frame) < len(annotations):
        partial = True
    frame = frame.iloc[:args.limit]
    rubric = read_system_prompt(PROMPTS_DIR, args.prompt_mode)
    state_dir = RESULTS_ROOT / "_codex_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    source = path.relative_to(DATA_DIR.resolve()).as_posix()
    db = sqlite3.connect(state_dir / "decisions.sqlite3", timeout=30)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS decisions (k TEXT PRIMARY KEY, value TEXT NOT NULL)")
            if args.submit:
                db.execute("BEGIN IMMEDIATE")
            pending, records = prepare(db, frame, source, judge, args.prompt_mode, rubric, args.batch_size, annotations)
            if args.submit:
                if not pending:
                    raise ValueError("Already complete. Omit --submit to export again.")
                reply = args.submit.read_text(encoding="utf-8")
                accept(db, reply, args.batch_id, make_batch(pending, judge, args.prompt_mode, rubric), pending)
                pending, records = prepare(db, frame, source, judge, args.prompt_mode, rubric, args.batch_size, annotations)
    finally:
        db.close()
    if pending:
        result = make_batch(pending, judge, args.prompt_mode, rubric)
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
