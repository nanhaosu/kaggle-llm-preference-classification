import argparse
import json
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, log_loss
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_preference.baseline import LABEL_COLUMNS  # noqa: E402
from llm_preference.blend import blend_probabilities, search_blend_weights  # noqa: E402
from llm_preference.data_contract import validate_official_training_frame  # noqa: E402
from llm_preference.prediction_cache import (  # noqa: E402
    PredictionCache,
    assert_aligned_caches,
    load_prediction_cache,
    save_prediction_cache,
)
from llm_preference.split import make_grouped_holdout  # noqa: E402
from llm_preference.transformer_data import (  # noqa: E402
    balanced_encode,
    labels_to_ids,
    prepare_transformer_text,
)


class PreferenceDataset(Dataset):
    def __init__(
        self, frame, texts, labels, tokenizer, max_length: int, balanced_fields: bool
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.texts = texts.reset_index(drop=True)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.balanced_fields = balanced_fields

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict:
        if self.balanced_fields:
            row = self.frame.iloc[index]
            encoded = balanced_encode(
                self.tokenizer,
                row["prompt"],
                row["response_a"],
                row["response_b"],
                self.max_length,
            )
        else:
            encoded = self.tokenizer(
                self.texts.iloc[index],
                truncation=True,
                max_length=self.max_length,
            )
        encoded["labels"] = int(self.labels[index])
        return encoded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=2_000)
    parser.add_argument("--full-data", action="store_true")
    parser.add_argument("--evaluate-checkpoint", action="store_true")
    parser.add_argument("--balanced-fields", action="store_true")
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Transformer experiment")
    set_seed(42)
    base_model_path = PROJECT_ROOT / "models" / "deberta-v3-small"
    checkpoint_name = (
        "deberta-v3-small-balanced"
        if args.balanced_fields
        else "deberta-v3-small-finetuned"
    )
    checkpoint_dir = PROJECT_ROOT / "models" / checkpoint_name
    model_path = checkpoint_dir if args.evaluate_checkpoint else base_model_path
    frame = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    validate_official_training_frame(frame)
    sample_size = None if args.full_data else args.sample_size
    if sample_size is not None:
        if sample_size < 30 or sample_size > len(frame):
            raise ValueError("sample-size must be between 30 and the training row count")
        frame = frame.sample(sample_size, random_state=42).sort_index()
    train_index, valid_index = make_grouped_holdout(frame)
    texts = prepare_transformer_text(frame)
    target_names = frame[LABEL_COLUMNS].idxmax(axis=1)
    label_ids = labels_to_ids(target_names)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, use_fast=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
        num_labels=3,
        id2label={index: label for index, label in enumerate(LABEL_COLUMNS)},
        label2id={label: index for index, label in enumerate(LABEL_COLUMNS)},
    )
    if not args.evaluate_checkpoint:
        model.gradient_checkpointing_enable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.to("cuda")
    torch.cuda.reset_peak_memory_stats()

    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train_dataset = PreferenceDataset(
        frame.iloc[train_index],
        texts.iloc[train_index],
        label_ids[train_index],
        tokenizer,
        args.max_length,
        args.balanced_fields,
    )
    valid_dataset = PreferenceDataset(
        frame.iloc[valid_index],
        texts.iloc[valid_index],
        label_ids[valid_index],
        tokenizer,
        args.max_length,
        args.balanced_fields,
    )
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        generator=generator,
        collate_fn=collator,
        pin_memory=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
    )

    started = perf_counter()
    if args.evaluate_checkpoint:
        train_batches = 0
        optimizer_steps = 0
        observed_loss = None
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        available_batches = len(train_loader)
        train_batches = min(
            available_batches, args.max_train_steps or available_batches
        )
        optimizer_steps = max(
            1,
            (train_batches + args.gradient_accumulation - 1)
            // args.gradient_accumulation,
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0, num_training_steps=optimizer_steps
        )
        scaler = torch.amp.GradScaler("cuda")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        observed_loss = 0.0
        for batch_index, batch in enumerate(train_loader):
            if batch_index >= train_batches:
                break
            batch = {
                key: value.to("cuda", non_blocking=True) for key, value in batch.items()
            }
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss
                scaled_loss = loss / args.gradient_accumulation
            scaler.scale(scaled_loss).backward()
            observed_loss += float(loss.detach().cpu())
            is_last = batch_index + 1 == train_batches
            if (batch_index + 1) % args.gradient_accumulation == 0 or is_last:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (batch_index + 1) % 100 == 0 or is_last:
                elapsed = perf_counter() - started
                print(
                    f"train_batch={batch_index + 1}/{train_batches} "
                    f"mean_loss={observed_loss / (batch_index + 1):.6f} "
                    f"elapsed_seconds={elapsed:.1f}",
                    flush=True,
                )
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)

    model.eval()
    probability_batches = []
    with torch.no_grad():
        for batch in valid_loader:
            labels = batch.pop("labels")
            batch = {key: value.to("cuda", non_blocking=True) for key, value in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**batch).logits
            probability_batches.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    probabilities = np.concatenate(probability_batches)
    valid_labels = label_ids[valid_index]
    metrics = {
        "model_name": "microsoft/deberta-v3-small",
        "model_revision": "a36c739020e01763fe789b4b85e2df55d6180012",
        "sample_size": sample_size,
        "max_train_steps": args.max_train_steps,
        "train_batches_completed": train_batches,
        "optimizer_steps": optimizer_steps,
        "max_length": args.max_length,
        "batch_size": 1,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "fp16": True,
        "gradient_checkpointing": True,
        "balanced_fields": args.balanced_fields,
        "validation_rows": len(valid_index),
        "observed_train_batch_loss": (
            None if observed_loss is None else observed_loss / train_batches
        ),
        "validation_log_loss": float(
            log_loss(valid_labels, probabilities, labels=[0, 1, 2])
        ),
        "validation_accuracy": float(
            accuracy_score(valid_labels, probabilities.argmax(axis=1))
        ),
        "runtime_seconds": round(perf_counter() - started, 3),
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }
    if args.full_data:
        cache = PredictionCache(
            ids=frame["id"].iloc[valid_index].to_numpy(),
            targets=target_names.iloc[valid_index].to_numpy(),
            probabilities=probabilities,
            model_name="deberta-v3-small",
            metadata=metrics,
        )
        cache_dir = PROJECT_ROOT / "data" / "processed" / "predictions"
        cache_name = (
            "deberta-v3-small-balanced.npz"
            if args.balanced_fields
            else "deberta-v3-small.npz"
        )
        save_prediction_cache(cache_dir / cache_name, cache)
        structure = load_prediction_cache(cache_dir / "structure.npz")
        sparse = load_prediction_cache(cache_dir / "separate-field-word-char.npz")
        assert_aligned_caches(cache, structure)
        assert_aligned_caches(cache, sparse)
        sparse_ensemble = blend_probabilities(
            sparse.probabilities, structure.probabilities, 0.4
        )
        blend_grid = search_blend_weights(
            cache.probabilities, sparse_ensemble, cache.targets
        )
        best = blend_grid.loc[blend_grid["validation_log_loss"].idxmin()]
        metrics["best_sparse_ensemble_weight"] = float(best["weight"])
        metrics["best_blend_validation_log_loss"] = float(
            best["validation_log_loss"]
        )
        metrics["target_validation_log_loss"] = 1.02
        metrics["target_reached"] = float(best["validation_log_loss"]) < 1.02
        blend_grid.to_csv(
            PROJECT_ROOT / "reports" / "transformer-blend-grid.csv", index=False
        )
        report_name = (
            "transformer-balanced-metrics.json"
            if args.balanced_fields
            else "transformer-metrics.json"
        )
    elif args.max_train_steps is not None:
        report_name = "transformer-smoke-metrics.json"
    else:
        report_name = "transformer-sample-metrics.json"
    (PROJECT_ROOT / "reports" / report_name).write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
