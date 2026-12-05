import argparse
import json
from pathlib import Path

from .common import read_rows, write_json


def build_parser():
    parser = argparse.ArgumentParser(description="Speaker-derived ideology regression")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="Download published raw inputs only")
    p.add_argument("--output", default="data/raw")
    p.add_argument("--congress", type=int, default=114, choices=[114])
    p = sub.add_parser("download-model", help="Download pinned pretrained weights only")
    p.add_argument("--output", help="Defaults to pretrained/<model>")
    p.add_argument(
        "--model", choices=["distilroberta-base", "bert-base-uncased"], default="distilroberta-base"
    )
    p = sub.add_parser("prepare", help="Join, clean, deduplicate, split; no model fitting")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--output", default="data/processed/congress114")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-words", type=int, default=50)
    p = sub.add_parser(
        "check-data", help="Automatic integrity/leakage checks; no performance evaluation"
    )
    p.add_argument("--data", default="data/processed/congress114")
    p = sub.add_parser("check-device", help="Inspect PyTorch; inference-only CUDA matrix check")
    p.add_argument("--require-cuda", action="store_true")
    p = sub.add_parser(
        "preflight", help="Pretrained encoder forward pass only; no loss or optimizer"
    )
    p.add_argument("--base-model", default="pretrained/distilroberta-base")
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--output", default="reports/preflight.json")
    p = sub.add_parser("train-baseline", help="FITTING: run manually; train/validation only")
    p.add_argument("--data", default="data/processed/congress114")
    p.add_argument("--output", required=True)
    p.add_argument("--kind", choices=["mean", "ridge"], default="ridge")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.1, 1, 10, 100])
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("train-transformer", help="FITTING: run manually; train/validation only")
    p.add_argument("--data", default="data/processed/congress114")
    p.add_argument("--output", required=True)
    p.add_argument("--base-model", default="pretrained/distilroberta-base")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=1, help="Speeches per microbatch")
    p.add_argument("--accumulation-steps", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--max-chunks", type=int, default=8)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--min-delta", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--no-mixed-precision", action="store_true")
    p.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Reduce activation memory by recomputing during backward",
    )
    p = sub.add_parser("evaluate", help="Validation by default; test requires explicit unlock")
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/processed/congress114")
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument(
        "--final-test", action="store_true", help="Explicitly authorize final test evaluation"
    )
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda:0"])
    p = sub.add_parser("select-ensemble", help="FITTING: select two-model blend on validation only")
    p.add_argument("--models", nargs=2, required=True)
    p.add_argument("--data", default="data/processed/congress114")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda:0"])
    p = sub.add_parser("predict", help="Inference on new speeches with a fitted model")
    p.add_argument("--model", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--file", help="UTF-8 file containing ONE complete speech")
    group.add_argument("--jsonl", help="Batch input, one JSON object with text per speech")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda:0"])
    p.add_argument("--output", help="Optional JSON output path")
    return parser


def main(argv=None):
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        if a.command == "download":
            from .download import download

            result = download(a.output, a.congress)
        elif a.command == "download-model":
            from .download import download_model

            result = download_model(a.output, a.model)
        elif a.command == "prepare":
            from .data import prepare

            result = prepare(a.raw, a.output, a.seed, a.min_words)
        elif a.command == "check-data":
            from .data import check_data

            result = check_data(a.data)
        elif a.command == "check-device":
            from .neural import check_device

            result = check_device(a.require_cuda)
        elif a.command == "preflight":
            from .neural import preflight

            result = preflight(a.base_model, a.require_cuda)
            write_json(a.output, result)
        elif a.command == "train-baseline":
            from .models import train_baseline

            result = train_baseline(a.data, a.output, a.kind, a.alphas, a.seed)
        elif a.command == "train-transformer":
            from .neural import train_transformer

            result = train_transformer(
                a.data,
                a.output,
                a.base_model,
                a.epochs,
                a.batch_size,
                a.accumulation_steps,
                a.learning_rate,
                a.max_length,
                a.max_chunks,
                a.patience,
                a.min_delta,
                a.seed,
                a.require_cuda,
                not a.no_mixed_precision,
                a.gradient_checkpointing,
            )
        elif a.command == "evaluate":
            from .models import evaluate

            result = evaluate(a.model, a.data, a.output, a.split, a.final_test, a.device)
        elif a.command == "select-ensemble":
            from .models import select_ensemble

            result = select_ensemble(a.models, a.data, a.output, a.device)
        else:
            from .models import INTERPRETATION, Predictor

            records = (
                read_rows(a.jsonl)
                if a.jsonl
                else [
                    {
                        "text": a.text
                        if a.text is not None
                        else Path(a.file).read_text(encoding="utf-8")
                    }
                ]
            )
            scores = Predictor(a.model, device=a.device).predict([r["text"] for r in records])
            result = [
                {
                    "id": r.get("id", i),
                    "score": float(p),
                    "outside_nominate_range": bool(abs(p) > 1),
                    "interpretation": INTERPRETATION,
                }
                for i, (r, p) in enumerate(zip(records, scores, strict=True))
            ]
            if a.output:
                write_json(a.output, result)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
