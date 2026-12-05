"""No estimator.fit, optimizer step, training loop, or calibration is executed by this suite."""

import copy
import math

import numpy as np
import pytest

from speeches_ideology.cli import build_parser
from speeches_ideology.common import sha256, write_json, write_rows
from speeches_ideology.data import (
    assign_splits,
    clean_text,
    deduplicate,
    load_splits,
    natural_key,
    pipe_rows,
    unique,
    validate_splits,
)
from speeches_ideology.download import MODEL_SPECS, download_model
from speeches_ideology.metrics import metrics, regression_metrics
from speeches_ideology.models import evaluate
from speeches_ideology.neural import aggregate_chunks, chunk_text


def row(i, text=None, politician=None):
    return {
        "speech_id": str(i),
        "politician_id": politician or f"P{i}",
        "target": i / 100,
        "text": text or f"The proposal number {i} deserves consideration.",
        "chamber": "H",
        "party": "X",
    }


def test_metadata_removed_but_substantive_party_mentions_remain():
    text = "Author: Jane Doe\nParty: R\nMr. DOE. The Republican proposal is expensive. (R-CA)"
    cleaned = clean_text(text)
    assert cleaned == "The Republican proposal is expensive."
    assert clean_text(cleaned) == cleaned
    assert clean_text("Mr. JONES. We should act.", "Mr. JONES") == "We should act."


def test_accent_normalization_for_exact_identity_join():
    assert natural_key("José", "Serrano", "H", "NY", 15, "M") == natural_key(
        "JOSE", "SERRANO", "H", "NY", "15", "M"
    )


def test_duplicate_and_malformed_raw_keys(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        unique([{"id": "1"}, {"id": "1"}], "id")
    p = tmp_path / "speeches_114.txt"
    p.write_text("speech_id|speech\n1|Contains | an embedded pipe.\n")
    assert list(pipe_rows(p))[0]["speech"] == "Contains | an embedded pipe."
    p.write_text("speech_id|speech\nbroken record\n")
    with pytest.raises(ValueError, match="Malformed"):
        list(pipe_rows(p))


def test_group_split_repeatability_and_no_leakage():
    rows = [row(i) for i in range(30)]
    rows += [
        dict(row(i), speech_id=f"second-{i}", text=f"Additional statement number {i}.")
        for i in range(30)
    ]
    first = assign_splits(rows)
    assert first == assign_splits(rows)
    assert first != assign_splits(rows, seed=9)
    assert sum(v["speeches"] for v in validate_splits(first).values()) == 60
    bad = copy.deepcopy(first)
    bad["val"].append(dict(bad["train"][0], speech_id="new", text="Another unique text."))
    with pytest.raises(ValueError, match="Politician leakage"):
        validate_splits(bad)


def test_missing_labels_and_inconsistent_person_labels():
    with pytest.raises(ValueError, match="label"):
        validate_splits({"train": [dict(row(1), target=math.nan)]})
    with pytest.raises(ValueError, match="Inconsistent labels"):
        validate_splits({"train": [row(1, politician="P"), row(2, politician="P")]})


def test_shared_text_removed_from_all_politicians_and_same_person_collapsed():
    retained, report = deduplicate(
        [
            row(1, "Common message."),
            row(2, "COMMON message!"),
            row(3, "Repeated message.", "A"),
            row(4, "Repeated message.", "A"),
        ]
    )
    assert [r["speech_id"] for r in retained] == ["3"]
    assert report == {"shared_text_across_politicians": 2, "repeat_text_same_politician": 1}


def test_no_test_read_by_default_loader_and_tamper_detection(tmp_path):
    files = {}
    for name, i in (("train", 1), ("val", 2)):
        path = tmp_path / f"{name}.jsonl"
        write_rows(path, [row(i)])
        files[path.name] = sha256(path)
    # Test file intentionally does not exist. Ordinary loading must never open it.
    write_json(tmp_path / "manifest.json", {"files": files})
    splits, _ = load_splits(tmp_path)
    assert set(splits) == {"train", "val"}
    (tmp_path / "train.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_splits(tmp_path)


def test_final_test_guard_before_any_model_or_data_access(tmp_path):
    with pytest.raises(ValueError, match="locked"):
        evaluate(tmp_path / "no-model", tmp_path / "no-data", tmp_path / "output", split="test")
    assert not (tmp_path / "output").exists()
    args = build_parser().parse_args(["evaluate", "--model", "m", "--output", "o"])
    assert args.split == "val" and not args.final_test


def test_metrics_constant_correlation_and_politician_aggregation():
    m = regression_metrics([-1, 0, 1], [-1, 1, 1])
    assert m["mae"] == pytest.approx(1 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt(1 / 3))
    assert regression_metrics([-1, 1], [0, 0])["pearson_r"] is None
    # Numerical noise after politician aggregation must not create spurious correlation.
    almost_constant = regression_metrics([-1, 1], [0.07594830872734068, 0.07594830872734069])
    assert almost_constant["pearson_r"] is None
    assert almost_constant["spearman_rho"] is None
    rows = [
        row(1, politician="A"),
        dict(row(2, politician="A"), target=0.01),
        row(3, politician="B"),
    ]
    assert metrics(rows, [0, 0.02, 0.03])["politician_mean"]["mae"] == pytest.approx(0)
    with pytest.raises(ValueError, match="Nonfinite"):
        regression_metrics([0], [np.nan])


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"input_ids": list(range(int(text)))}

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def build_inputs_with_special_tokens(self, ids):
        return [-1] + ids + [-2]


def test_chunk_bounds_and_beginning_middle_end_coverage():
    chunks, stats = chunk_text("100", Tokenizer(), max_length=12, max_chunks=3)
    assert stats["total_chunks"] == 10
    assert stats["chunk_positions"] == [0, 4, 9]
    assert chunks[0]["input_ids"][1] == 0
    assert chunks[-1]["input_ids"][-2] == 99
    assert all(len(c["input_ids"]) <= 12 for c in chunks)
    assert all(len(c["attention_mask"]) == len(c["input_ids"]) for c in chunks)


def test_chunk_aggregation_equal_speech_weight_inference_only():
    import torch

    with torch.inference_mode():
        result = aggregate_chunks(torch.tensor([[1.0], [3.0], [8.0]]), [2, 1])
    assert result.tolist() == [2, 8]


def test_bert_download_cache_identity_and_checksum_guard(tmp_path, monkeypatch):
    import huggingface_hub

    def no_network(*args, **kwargs):
        raise AssertionError("A complete verified cache must never download")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", no_network)
    files = ["config.json", "model.safetensors", "tokenizer.json", "vocab.txt"]
    for name in files:
        (tmp_path / name).write_bytes(b"test fixture only; not model weights")
    spec = MODEL_SPECS["bert-base-uncased"]
    manifest = {
        "repository": spec["repository"],
        "revision": spec["revision"],
        "files": {name: sha256(tmp_path / name) for name in files},
        "fine_tuned": False,
    }
    write_json(tmp_path / "source.json", manifest)
    assert download_model(tmp_path, "bert-base-uncased") == manifest
    with pytest.raises(ValueError, match="another pretrained model"):
        download_model(tmp_path, "distilroberta-base")
    (tmp_path / "vocab.txt").write_text("tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        download_model(tmp_path, "bert-base-uncased")


def test_bert_tokenizer_chunking_and_padding(tmp_path):
    from transformers import BertTokenizerFast

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nwe\nshould\nact\n.\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    chunks, stats = chunk_text("We should act. " * 20, tokenizer, max_length=12, max_chunks=3)
    assert stats["total_chunks"] == 8 and stats["chunk_positions"] == [0, 4, 7]
    assert all(c["input_ids"][0] == tokenizer.cls_token_id for c in chunks)
    assert all(c["input_ids"][-1] == tokenizer.sep_token_id for c in chunks)
    padded = tokenizer.pad(chunks, padding=True, return_tensors="np")
    assert padded["input_ids"].shape == (3, 12)
    assert padded["attention_mask"].shape == (3, 12)


def test_bert_comparison_cli_options():
    parser = build_parser()
    a = parser.parse_args(["download-model", "--model", "bert-base-uncased"])
    assert a.model == "bert-base-uncased" and a.output is None
    assert parser.parse_args(["download-model"]).model == "distilroberta-base"
    a = parser.parse_args(
        [
            "train-transformer",
            "--output",
            "new-run",
            "--base-model",
            "pretrained/bert-base-uncased",
            "--gradient-checkpointing",
        ]
    )
    assert a.gradient_checkpointing and a.learning_rate == 1e-5
