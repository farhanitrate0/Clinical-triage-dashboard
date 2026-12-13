"""Fine-tune XLM-RoBERTa with LoRA on synthetic data and score it on the test set.

Epochs and learning rate are fixed; the test set is only used to score.

This is the second configuration. The first (learning rate 5e-4, no warmup or
clipping) diverged for one seed: see results/lora_first_config.json.
"""

import json
import statistics

import torch
from metrics import LABELS, ROOT, load, score
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

MODEL = "xlm-roberta-base"
SEEDS = (0, 1, 2)
EPOCHS = 4
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
MAX_LENGTH = 64


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    train_rows, test_rows = load("train.tsv"), load("test.tsv")

    def collate(rows):
        batch = tokenizer(
            [row["text"] for row in rows],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor([LABELS.index(row["label"]) for row in rows])
        return batch.to(device)

    runs = []
    for seed in SEEDS:
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, num_labels=len(LABELS)
        )
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.1
            ),
        ).to(device)
        loader = DataLoader(
            train_rows, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate
        )
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE
        )

        steps = EPOCHS * len(loader)
        scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

        model.train()
        for epoch in range(EPOCHS):
            total = 0.0
            for batch in loader:
                loss = model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                total += loss.item()
            print(f"seed {seed} epoch {epoch + 1}: loss {total / len(loader):.4f}")

        model.eval()
        with torch.no_grad():
            predictions = [
                LABELS[index]
                for start in range(0, len(test_rows), BATCH_SIZE)
                for index in model(**collate(test_rows[start : start + BATCH_SIZE]))
                .logits.argmax(-1)
                .tolist()
            ]
        runs.append(
            {
                "seed": seed,
                "scores": score(test_rows, predictions),
                "predictions": predictions,
            }
        )
        print(f"seed {seed}: {runs[-1]['scores']['overall']}")
        model.save_pretrained(ROOT / "checkpoints" / f"seed{seed}")

    mean = {
        group: {
            key: statistics.mean(run["scores"][group][key] for run in runs)
            for key in runs[0]["scores"][group]
        }
        for group in runs[0]["scores"]
    }
    result = {
        "model": MODEL,
        "train_size": len(train_rows),
        "test_size": len(test_rows),
        "mean": mean,
        "runs": runs,
    }
    path = ROOT / "results" / "lora.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(mean, indent=2))


if __name__ == "__main__":
    main()
