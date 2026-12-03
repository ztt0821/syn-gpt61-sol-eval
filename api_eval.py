"""Run the shared Syn score requests using the OpenAI Chat Completions client."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path

from codex_eval import (
    ANNOTATED_MODES, DEFAULT_BATCH_SIZES, apply_decision, decode_scores, open_state,
    read_planned_source, resolve_source,
)
from codex_results import unified_summary, write_results
from eval_common import DATA_DIR, PROMPTS_DIR, RESULTS_ROOT, discover_tasks, sanitize_model_tag
from judge_input import load_annotations, read_system_prompt


def request_scores(client, request, temperature, reasoning_effort, max_retries):
    kwargs = {"model": request["judge_model"], "messages": request["messages"],
              "temperature": temperature}
    if reasoning_effort and reasoning_effort.lower() != "none":
        kwargs["reasoning_effort"] = reasoning_effort
    for attempt in range(1, max_retries + 1):
        try:
            reply = client.chat.completions.create(**kwargs)
            raw = (reply.choices[0].message.content or "").strip()
            decode_scores(raw, request)
            return raw
        except Exception:
            if attempt == max_retries:
                raise
            time.sleep(min(2.0 ** attempt, 30.0))


def evaluate_file(path, args, client, db, rubric, annotations, output_root):
    source, partial, records, batches = read_planned_source(
        path, args.judge_model, args.prompt_mode, rubric, args.batch_size, annotations, args.limit,
    )
    records_by_id = {r["row_id"]: r for r in records}
    futures = {}
    errors = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for _, request in batches:
            key = request["batch_id"]
            previous = db.execute("SELECT value FROM decisions WHERE k=?", (key,)).fetchone()
            if previous is not None:
                apply_decision(records_by_id, request, decode_scores(previous[0], request))
                continue
            future = pool.submit(
                request_scores, client, request, args.temperature, args.reasoning_effort, args.max_retries,
            )
            futures[future] = request

        for future in as_completed(futures):
            request = futures[future]
            key = request["batch_id"]
            try:
                raw = future.result()
            except Exception as exc:
                errors.append(f"{key}: {type(exc).__name__}: {str(exc)[:240]}")
                continue
            # Concurrent runs can finish the same request. Everyone exports the first committed score.
            with db:
                db.execute("INSERT OR IGNORE INTO decisions(k,value) VALUES(?,?)", (key, raw))
                saved = db.execute("SELECT value FROM decisions WHERE k=?", (key,)).fetchone()[0]
            apply_decision(records_by_id, request, decode_scores(saved, request))
    if errors:
        print(f"{source}: {len(errors)} failed batches remain pending. First failure: {errors[0]}",
              file=sys.stderr, flush=True)
        return False

    files = write_results(path, output_root / Path(source).parent, args.judge_model, records, partial,
                          prompt_mode=args.prompt_mode, batch_size=args.batch_size)
    result = {"stage": "complete", "source": source, "judge_model": args.judge_model,
              "prompt_mode": args.prompt_mode, "batch_size": args.batch_size, "rows": len(records),
              "sample": partial, "files": [str(f) for f in files]}
    if args.prompt_mode in ANNOTATED_MODES:
        result.update(unified_summary(records, include_closed_gpt=args.prompt_mode == "unified_all_0_5"))
    else:
        scores = [r["score"] for r in records if r["score"] is not None]
        result.update(scored=len(scores), mean_valid=sum(scores) / len(scores) if scores else None)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Score one workbook or an unambiguous model/condition.")
    parser.add_argument("--models", help="Comma-separated model names.")
    parser.add_argument("--ratios", choices=("0.3", "0.6", "0.9", "all"), default=os.getenv("RUN_RATIOS", "0.9"))
    parser.add_argument("--dry-run", action="store_true", help="List selected inputs without contacting the API.")
    parser.add_argument("--limit", "--smoke-test", type=int, help="First N source rows per selected workbook.")
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "gpt-6.1-sol"))
    parser.add_argument("--prompt-mode", choices=tuple(DEFAULT_BATCH_SIZES),
                        default=os.getenv("PROMPT_MODE", "unified_all_0_5"))
    parser.add_argument("--batch-size", type=int, default=os.getenv("BATCH_SIZE"),
                        help="Default for unified_all_0_5: 10.")
    parser.add_argument("--temperature", type=float, default=os.getenv("TEMPERATURE", "0"))
    parser.add_argument("--reasoning-effort", default=os.getenv("REASONING_EFFORT", "medium"))
    parser.add_argument("--concurrency", type=int, default=os.getenv("CONCURRENCY", "16"))
    parser.add_argument("--timeout", type=float, default=os.getenv("REQUEST_TIMEOUT", "180"))
    parser.add_argument("--max-retries", type=int, default=os.getenv("MAX_RETRIES", "5"),
                        help="Maximum attempts per original batch; exhaustions stay pending.")
    parser.add_argument("--no-global-cache", action="store_true",
                        default=os.getenv("ENABLE_GLOBAL_CACHE", "true").strip().lower() not in {"1", "true", "yes", "on"},
                        help="Compatibility flag. Decisions always resume by source and original batch.")
    args = parser.parse_args(argv)
    if args.prompt_mode not in DEFAULT_BATCH_SIZES:
        parser.error("Unsupported prompt mode.")
    if args.batch_size is None:
        args.batch_size = DEFAULT_BATCH_SIZES[args.prompt_mode]
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and source limit must be positive.")
    if args.prompt_mode == "syn_0_3" and args.batch_size != 1:
        parser.error("Original SYN scores one question per request. Use --batch-size 1.")
    args.judge_model = args.judge_model.strip()
    if (not args.judge_model or args.judge_model in {".", ".."} or
            sanitize_model_tag(args.judge_model) != args.judge_model):
        parser.error("Invalid judge model identifier.")
    if (args.concurrency < 1 or args.max_retries < 1 or not math.isfinite(args.timeout)
            or args.timeout <= 0 or not math.isfinite(args.temperature)):
        parser.error("Specify positive concurrency, retries and timeout, and a finite temperature.")
    model_names = args.models if args.models is not None else ("" if args.source else os.getenv("MODELS", ""))
    models = [m.strip() for m in model_names.split(",") if m.strip()] or None
    if args.source and models:
        parser.error("Select an explicit --source or use --models.")
    tasks = [resolve_source(args.source)] if args.source else discover_tasks(models, args.ratios)
    if args.dry_run:
        print(json.dumps({"count": len(tasks), "sources": [p.relative_to(DATA_DIR).as_posix() for p in tasks]},
                         ensure_ascii=False, indent=2))
        return
    if not tasks:
        parser.error("No workbooks matched the selection.")

    try:
        from openai import OpenAI
    except ImportError:
        parser.error("Install the OpenAI SDK to run the API transport.")
    client = OpenAI(timeout=args.timeout, max_retries=0)
    # Model deployment, endpoint and inference settings can change scores; keep their runs separate.
    settings = [args.judge_model, str(client.base_url), getattr(client, "organization", None),
                getattr(client, "project", None), args.temperature, args.reasoning_effort]
    config = hashlib.sha256(json.dumps(settings, ensure_ascii=False).encode()).hexdigest()[:20]
    output_root = RESULTS_ROOT / f"api_{args.prompt_mode}_{args.judge_model}_b{args.batch_size}_{config}"
    annotations = load_annotations() if args.prompt_mode in ANNOTATED_MODES else None
    rubric = read_system_prompt(PROMPTS_DIR, args.prompt_mode)
    failed = 0
    try:
        with closing(open_state(RESULTS_ROOT / "_api_state" / config)) as db:
            for path in tasks:
                if not evaluate_file(path, args, client, db, rubric, annotations, output_root):
                    failed += 1
    finally:
        client.close()
    if failed:
        raise SystemExit(f"{failed} workbook(s) incomplete; rerun the same command to retry pending batches.")


def cli():
    try:
        main()
    except (ValueError, OSError, sqlite3.Error) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    cli()
