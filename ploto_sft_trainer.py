"""Supervised instruction fine-tuning utilities for PLOTO V7."""
import json
import random
from pathlib import Path


def _default_prompt(instruction, language_code=None):
    """Use one stable role marker across languages so training and inference match."""
    return f"User: {instruction}\nPLOTO:"

def build_sft_examples(records, tokenizer, max_seq_len=384):
    """Encode instruction/response pairs and mask prompt tokens from the loss."""
    if max_seq_len < 8:
        raise ValueError("max_seq_len must be at least 8")
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    if bos_id is None or eos_id is None:
        raise ValueError("Tokenizer must define [BOS] and [EOS].")

    examples = []
    for record in records:
        instruction = str(record.get("instruction", record.get("prompt", ""))).strip()
        response = str(record.get("response", "")).strip()
        if len(instruction) < 3 or len(response) < 2:
            continue
        prompt_text = str(record.get("prompt", "")).strip()
        if not prompt_text:
            prompt_text = _default_prompt(instruction, record.get("language_code", ""))
        prompt_ids = list(tokenizer.encode(prompt_text).ids)
        answer_ids = list(tokenizer.encode(response).ids)
        if not prompt_ids or not answer_ids:
            continue

        # Reserve up to one third of the context for the instruction so long
        # answers cannot crowd the actual question out of the training example.
        prompt_budget = min(len(prompt_ids), max(1, max_seq_len // 3))
        prompt_ids = prompt_ids[-prompt_budget:]
        answer_budget = max_seq_len - len(prompt_ids) - 2
        answer_ids = answer_ids[:answer_budget]
        sequence = [int(bos_id)] + prompt_ids + answer_ids + [int(eos_id)]
        prompt_length = 1 + len(prompt_ids)
        input_ids = sequence[:-1]
        labels = sequence[1:]
        labels[: max(0, prompt_length - 1)] = [-100] * max(0, prompt_length - 1)
        if any(token != -100 for token in labels):
            examples.append({"input_ids": input_ids, "labels": labels,
                             "language_code": str(record.get("language_code", "unknown")).lower()})
    return examples


def load_sft_jsonl(path, tokenizer, max_seq_len=384):
    records = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid SFT JSONL line {line_number}: {exc}") from exc
    return build_sft_examples(records, tokenizer, max_seq_len=max_seq_len)


def collate_sft_batch(examples, pad_token_id, device):
    """Pad a variable-length batch and return its attention padding mask."""
    import torch

    if not examples:
        raise ValueError("Cannot collate an empty SFT batch.")
    width = max(len(item["input_ids"]) for item in examples)
    batch_size = len(examples)
    x = torch.full((batch_size, width), int(pad_token_id), dtype=torch.long)
    y = torch.full((batch_size, width), -100, dtype=torch.long)
    padding_mask = torch.ones((batch_size, width), dtype=torch.bool)
    for row, item in enumerate(examples):
        length = len(item["input_ids"])
        x[row, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
        y[row, :length] = torch.tensor(item["labels"], dtype=torch.long)
        padding_mask[row, :length] = False
    return x.to(device), y.to(device), padding_mask.to(device)


def run_sft_finetuning(model, tokenizer, device, dataset_path, output_dir,
                       steps=1500, batch_size=8, max_seq_len=384,
                       learning_rate=5e-5, eval_interval=250, seed=42):
    """Fine-tune only on assistant response tokens and save the best checkpoint."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    examples = load_sft_jsonl(dataset_path, tokenizer, max_seq_len=max_seq_len)
    if len(examples) < 100:
        raise RuntimeError(f"Not enough valid instruction examples: {len(examples)}")
    # Hold out examples within each language bucket so high-resource languages
    # cannot dominate validation while smaller languages disappear from it.
    language_buckets = {}
    for example in examples:
        language_buckets.setdefault(example.get("language_code", "unknown"), []).append(example)
    split_rng = random.Random(seed)
    train_examples, val_examples = [], []
    for code in sorted(language_buckets):
        bucket = language_buckets[code]
        split_rng.shuffle(bucket)
        holdout = max(1, int(round(len(bucket) * 0.05))) if len(bucket) >= 2 else 0
        val_examples.extend(bucket[:holdout])
        train_examples.extend(bucket[holdout:])
    split_rng.shuffle(train_examples)
    split_rng.shuffle(val_examples)
    if not val_examples or not train_examples:
        raise RuntimeError("SFT stratified train/validation split is empty.")

    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        raise RuntimeError("Tokenizer is missing [PAD].")
    use_cuda = str(device).startswith("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    rng = random.Random(seed + 1)
    # Use a fixed, language-stratified validation sample at every checkpoint.
    # This removes metric noise from drawing new random batches on each evaluation.
    validation_order = list(range(len(val_examples)))
    random.Random(seed + 2).shuffle(validation_order)
    validation_batch_count = min(16, max(1, (len(validation_order) + batch_size - 1) // batch_size))
    validation_batches = []
    for batch_index in range(validation_batch_count):
        start = batch_index * batch_size
        selected_ids = validation_order[start:start + batch_size]
        if not selected_ids:
            continue
        validation_batches.append(collate_sft_batch(
            [val_examples[index] for index in selected_ids], pad_id, device
        ))

    def batch_from(source):
        selected = [source[rng.randrange(len(source))] for _ in range(batch_size)]
        return collate_sft_batch(selected, pad_id, device)

    def evaluate():
        model.eval()
        values = []
        with torch.no_grad():
            for xb, yb, mask in validation_batches:
                if use_cuda:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logits = model(xb, src_key_padding_mask=mask)
                        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                               yb.reshape(-1), ignore_index=-100)
                else:
                    logits = model(xb, src_key_padding_mask=mask)
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                           yb.reshape(-1), ignore_index=-100)
                values.append(float(loss.item()))
        return float(np.mean(values))

    best_val = float("inf")
    best_state = None
    history = []
    for step in range(1, int(steps) + 1):
        model.train()
        xb, yb, mask = batch_from(train_examples)
        optimizer.zero_grad(set_to_none=True)
        if use_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(xb, src_key_padding_mask=mask)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                       yb.reshape(-1), ignore_index=-100)
        else:
            logits = model(xb, src_key_padding_mask=mask)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   yb.reshape(-1), ignore_index=-100)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % int(eval_interval) == 0 or step == int(steps):
            val_loss = evaluate()
            history.append({"step": step, "train_loss": float(loss.item()),
                            "validation_loss": val_loss})
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            print(f"SFT {step}/{steps} train={loss.item():.4f} "
                  f"validation={val_loss:.4f} best={best_val:.4f}")

    if best_state is None:
        raise RuntimeError("SFT did not produce a valid checkpoint.")
    model.load_state_dict(best_state, strict=True)
    model.to(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "ploto_v7_checkpoint.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab_size": model.token_embedding.num_embeddings,
        "context_size": model.context_size,
        "embed_dim": model.token_embedding.embedding_dim,
        "steps": int(steps),
        "stage": "supervised_instruction_finetuning",
        "best_validation_loss": best_val,
        "training_history": history,
    }, checkpoint_path)
    report = {
        "status": "completed",
        "stage": "supervised_instruction_finetuning",
        "datasets": [
            "CohereLabs/aya_dataset",
            "CohereLabs/aya_collection_language_split/algerian_arabic",
            "AdaMLLab/smolkalam-arabic-conversational-sft",
        ],
        "license": "Apache-2.0",
        "examples": len(examples),
        "train_examples": len(train_examples),
        "validation_examples": len(val_examples),
        "validation_languages": sorted({item.get("language_code", "unknown") for item in val_examples}),
        "validation_strategy": "stratified 5% per language; fixed deterministic validation batches",
        "validation_batches": len(validation_batches),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "max_sequence_length": int(max_seq_len),
        "best_validation_loss": best_val,
        "history": history,
        "checkpoint": str(checkpoint_path),
        "loss_masking": "assistant response tokens only",
        "prompt_format": "User: <instruction> followed by a real newline and PLOTO:",
    }
    report_path = output_dir / "ploto_v7_sft_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
