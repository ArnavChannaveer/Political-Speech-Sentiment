"""Chunked BERT/RoBERTa scalar regression. All fitting is behind train_transformer."""

import math
import os
import random
from pathlib import Path

import numpy as np

from .common import empty_output, read_json, sha256, versions, write_json, write_predictions
from .data import load_splits
from .metrics import metrics

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def check_device(require_cuda=False):
    import torch

    available = torch.cuda.is_available()
    if require_cuda and not available:
        raise RuntimeError(
            "CUDA is hidden/unavailable here. Use the CUDA environment from your "
            "normal host terminal; restricted sandboxes can hide a working GPU."
        )
    report = {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": available,
        "device": "cuda:0" if available else "cpu",
        "cuda_matmul_passed": None,
    }
    if available:
        report["gpu"] = torch.cuda.get_device_name(0)
        report["memory_gib"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
        with torch.inference_mode():
            a = torch.ones((32, 32), device="cuda")
            report["cuda_matmul_passed"] = bool(torch.allclose(a @ a, torch.full_like(a, 32)))
        if not report["cuda_matmul_passed"]:
            raise RuntimeError("CUDA matrix check failed")
    return report


def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    # Fail rather than silently using a known nondeterministic kernel.
    torch.use_deterministic_algorithms(True)


def chunk_text(text, tokenizer, max_length=384, max_chunks=8):
    if not 8 <= max_length <= 512 or max_chunks < 1:
        raise ValueError("Use 8 <= max_length <= 512 and positive max_chunks")
    ids = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    width = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    chunks = [ids[i : i + width] for i in range(0, len(ids), width)] or [[]]
    total = len(chunks)
    if total > max_chunks:
        # Deterministic coverage of beginning, middle, and end; no leading-only truncation.
        positions = np.linspace(0, total - 1, max_chunks).round().astype(int).tolist()
        chunks = [chunks[i] for i in positions]
    else:
        positions = list(range(total))
    encoded = [
        {
            "input_ids": tokenizer.build_inputs_with_special_tokens(c),
            "attention_mask": [1] * (len(c) + tokenizer.num_special_tokens_to_add(False)),
        }
        for c in chunks
    ]
    return encoded, {
        "total_chunks": total,
        "used_chunks": len(chunks),
        "chunk_positions": positions,
        "tokens": len(ids),
        "used_tokens": sum(len(c) for c in chunks),
    }


def aggregate_chunks(logits, counts):
    """A speech contributes once regardless of its number of chunks."""
    import torch

    return torch.stack([x.float().mean() for x in torch.split(logits.reshape(-1), counts)])


def encode_speeches(texts, tokenizer, max_length, max_chunks):
    encoded, stats = [], []
    for text in texts:
        chunks, report = chunk_text(text, tokenizer, max_length, max_chunks)
        encoded.append(chunks)
        stats.append(report)
    return encoded, {
        "speeches": len(texts),
        "chunks_used": sum(s["used_chunks"] for s in stats),
        "speeches_subsampled": sum(s["total_chunks"] > s["used_chunks"] for s in stats),
        "token_coverage": sum(s["used_tokens"] for s in stats)
        / max(1, sum(s["tokens"] for s in stats)),
    }


def padded_batch(encoded, indices, tokenizer, device):
    counts = [len(encoded[i]) for i in indices]
    features = [chunk for i in indices for chunk in encoded[i]]
    batch = tokenizer.pad(features, padding=True, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}, counts


def score_encoded(model, encoded, tokenizer, device, batch_size):
    import torch

    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            indices = list(range(start, min(start + batch_size, len(encoded))))
            batch, counts = padded_batch(encoded, indices, tokenizer, device)
            logits = model(**batch).logits
            scores.extend(aggregate_chunks(logits, counts).cpu().tolist())
    return np.asarray(scores)


class NeuralPredictor:
    def __init__(self, root, settings, device="auto"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        for name, digest in settings["model_files"].items():
            if sha256(root / "best" / name) != digest:
                raise ValueError(f"Transformer checksum mismatch: {name}")
        self.device = (
            ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        self.settings = settings
        self.tokenizer = AutoTokenizer.from_pretrained(
            root / "best", local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            root / "best", local_files_only=True, trust_remote_code=False
        ).to(self.device)

    def predict(self, texts):
        encoded, _ = encode_speeches(
            texts, self.tokenizer, self.settings["max_length"], self.settings["max_chunks"]
        )
        return score_encoded(
            self.model, encoded, self.tokenizer, self.device, self.settings["batch_size"]
        )


def preflight(base_model="pretrained/distilroberta-base", require_cuda=False):
    """Inference only on a pretrained encoder. No regression head, loss, or optimizer."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = check_device(require_cuda)
    root = Path(base_model)
    source = read_json(root / "source.json")
    for name, digest in source["files"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Pretrained checksum mismatch: {name}")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = (
        AutoModel.from_pretrained(
            root, local_files_only=True, trust_remote_code=False, add_pooling_layer=False
        )
        .to(device["device"])
        .eval()
    )
    text = "We should examine the proposal and its effects on public services. " * 100
    encoded, coverage = encode_speeches([text], tokenizer, 384, 8)
    batch, counts = padded_batch(encoded, [0], tokenizer, device["device"])
    with torch.inference_mode():
        hidden = model(**batch).last_hidden_state
        passed = bool(torch.isfinite(hidden).all())
    if not passed:
        raise RuntimeError("Nonfinite pretrained encoder output")
    return {
        "inference_only": True,
        "fitting_performed": False,
        "device": device,
        "encoder_shape": list(hidden.shape),
        "finite_output": passed,
        "chunks_in_speech": counts,
        "coverage": coverage,
        "pretrained": source,
        "versions": versions(),
    }


def train_transformer(
    data_dir,
    output,
    base_model="pretrained/distilroberta-base",
    epochs=10,
    batch_size=1,
    accumulation_steps=8,
    learning_rate=1e-5,
    max_length=384,
    max_chunks=8,
    patience=2,
    min_delta=0.0,
    seed=42,
    require_cuda=False,
    mixed_precision=True,
    gradient_checkpointing=False,
):
    """FITTING ENTRY POINT. Train/val only; speech-level MSE and val MAE checkpointing."""
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .models import INTERPRETATION

    if min(epochs, batch_size, accumulation_steps, patience) < 1 or learning_rate <= 0:
        raise ValueError("Epochs, batch size, accumulation, patience, and LR must be positive")
    if min_delta < 0:
        raise ValueError("min_delta cannot be negative")
    device_report = check_device(require_cuda)
    device = device_report["device"]
    seed_everything(seed)
    splits, manifest = load_splits(data_dir)  # Deliberately never opens test.jsonl.
    root = Path(base_model)
    source = read_json(root / "source.json")
    for name, digest in source["files"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Pretrained checksum mismatch: {name}")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        root,
        num_labels=1,
        problem_type="regression",
        local_files_only=True,
        trust_remote_code=False,
    ).to(device)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    out = empty_output(output)
    encoded, coverage = {}, {}
    for name, rows in splits.items():
        encoded[name], coverage[name] = encode_speeches(
            [r["text"] for r in rows], tokenizer, max_length, max_chunks
        )
    y = torch.tensor([r["target"] for r in splits["train"]], dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    use_amp = mixed_precision and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    settings = {
        "backend": "transformer",
        "backbone": str(root.resolve()),
        "pretrained": source,
        "epochs": epochs,
        "batch_size": batch_size,
        "accumulation_steps": accumulation_steps,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "max_chunks": max_chunks,
        "chunk_selection": "nonoverlapping; evenly spaced if over cap",
        "aggregation": "mean chunk logits per speech at training and inference",
        "loss": "MSE on speech means, equal weight per speech",
        "seed": seed,
        "patience": patience,
        "min_delta": min_delta,
        "mixed_precision": use_amp,
        "gradient_checkpointing": gradient_checkpointing,
        "weight_decay": 0.01,
        "gradient_clip_norm": 1.0,
        "selection_metric": "validation speech MAE",
        "device": device_report,
        "data_manifest_sha256": sha256(Path(data_dir) / "manifest.json"),
        "data_manifest": manifest,
        "versions": versions(),
        "coverage": coverage,
        "interpretation": INTERPRETATION,
    }
    write_json(out / "run_settings.json", settings)
    best_mae, patience_reference, stale, best_epoch, history = math.inf, math.inf, 0, None, []
    rng = random.Random(seed)
    for epoch in range(1, epochs + 1):
        order = list(range(len(encoded["train"])))
        rng.shuffle(order)
        batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        model.train()
        epoch_loss, count = 0.0, 0
        # Accumulate exact mean speech loss, including the final partial accumulation group.
        for group_start in tqdm(
            range(0, len(batches), accumulation_steps),
            desc=f"epoch {epoch}/{epochs}",
            unit="update",
        ):
            group = batches[group_start : group_start + accumulation_steps]
            denominator = sum(len(b) for b in group)
            optimizer.zero_grad(set_to_none=True)
            for indices in group:
                batch, counts = padded_batch(encoded["train"], indices, tokenizer, device)
                with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
                    logits = model(**batch).logits
                    predicted = aggregate_chunks(logits, counts)
                    loss_sum = torch.nn.functional.mse_loss(predicted, y[indices], reduction="sum")
                if not torch.isfinite(loss_sum):
                    raise RuntimeError("Nonfinite training loss; stopped")
                scaler.scale(loss_sum / denominator).backward()
                epoch_loss += loss_sum.detach().item()
                count += len(indices)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        scores = score_encoded(model, encoded["val"], tokenizer, device, batch_size)
        report = metrics(splits["val"], scores)
        mae = report["speech"]["mae"]
        history.append({"epoch": epoch, "train_mse": epoch_loss / count, "validation": report})
        write_json(out / "history.json", history)
        print(
            f"epoch={epoch} train_mse={epoch_loss / count:.6f} validation_mae={mae:.6f}", flush=True
        )
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            model.save_pretrained(out / "best", safe_serialization=True)
            tokenizer.save_pretrained(out / "best")
            write_predictions(out / "validation_predictions.csv", splits["val"], scores)
            settings["validation_metrics"] = report
        if mae < patience_reference - min_delta:
            patience_reference, stale = mae, 0
        else:
            stale += 1
        if stale >= patience:
            break
    # Inference reloads the best saved checkpoint, never the last epoch implicitly.
    settings.update(
        {
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "stopped_early": len(history) < epochs,
            "model_files": {p.name: sha256(p) for p in (out / "best").iterdir() if p.is_file()},
        }
    )
    write_json(out / "settings.json", settings)
    return {"best_epoch": best_epoch, "validation": settings["validation_metrics"]}
