import argparse
import time
from typing import Iterator

import numpy as np
import torch
from torch.nn import functional as F

from .constants import LN_2, VOCAB_SIZE
from .model import ByteGRU


def train_model(
    model: ByteGRU,
    train_data: bytes,
    validation_data: bytes,
    seed_context: bytes,
    args: argparse.Namespace,
) -> float:
    train_ids = torch.from_numpy(
        np.frombuffer(train_data, dtype=np.uint8).astype(np.int64)
    )
    sequence_length = min(args.sequence_length, len(train_data) - 1)
    if sequence_length < 1:
        raise ValueError("Training data must contain at least two bytes")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    offsets = torch.arange(sequence_length)
    log_interval = max(1, args.steps_per_epoch // 5)
    final_validation_nats = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        loss_sum = 0.0
        token_count = 0

        for step in range(1, args.steps_per_epoch + 1):
            step_started = time.perf_counter()
            starts = torch.randint(
                0, len(train_data) - sequence_length, (args.batch_size,)
            )
            input_ids = train_ids[starts[:, None] + offsets]
            targets = train_ids[starts[:, None] + offsets + 1]

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(input_ids)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            step_loss = float(loss.item())
            loss_sum += step_loss * args.batch_size * sequence_length
            token_count += args.batch_size * sequence_length
            if step % log_interval == 0 or step == args.steps_per_epoch:
                print(
                    f"Epoch {epoch}/{args.epochs} step {step}/{args.steps_per_epoch}: "
                    f"train_bpb={step_loss / LN_2:.4f}, "
                    f"step_seconds={time.perf_counter() - step_started:.3f}"
                )

        model.eval()
        final_validation_nats = evaluate_validation_nats(
            model, seed_context, validation_data, args.chunk_size
        )
        elapsed = time.perf_counter() - epoch_started
        train_bpb = loss_sum / token_count / LN_2
        validation_bpb = final_validation_nats / len(validation_data) / LN_2
        print(
            f"Epoch {epoch}/{args.epochs} complete: train_bpb={train_bpb:.4f}, "
            f"validation_bpb={validation_bpb:.4f}, epoch_seconds={elapsed:.2f}"
        )
    return final_validation_nats


def iter_prediction_chunks(
    model: ByteGRU,
    seed_context: bytes,
    target_data: bytes,
    chunk_size: int,
) -> Iterator[tuple[bytes, torch.Tensor]]:
    """Yield teacher-forced logits aligned with target bytes, carrying GRU state."""
    if not seed_context:
        raise ValueError("A non-empty seed context is required")
    hidden: torch.Tensor | None = None
    with torch.inference_mode():
        if len(seed_context) > 1:
            warmup = torch.from_numpy(
                np.frombuffer(seed_context[:-1], dtype=np.uint8)
                .astype(np.int64)
                .reshape(1, -1)
            )
            _, hidden = model(warmup, hidden)

        previous_byte = seed_context[-1]
        for offset in range(0, len(target_data), chunk_size):
            target_chunk = target_data[offset : offset + chunk_size]
            input_bytes = bytes((previous_byte,)) + target_chunk[:-1]
            input_ids = torch.from_numpy(
                np.frombuffer(input_bytes, dtype=np.uint8)
                .astype(np.int64)
                .reshape(1, -1)
            )
            logits, hidden = model(input_ids, hidden)
            yield target_chunk, logits[0]
            previous_byte = target_chunk[-1]


def evaluate_validation_nats(
    model: ByteGRU, seed_context: bytes, validation_data: bytes, chunk_size: int
) -> float:
    model.eval()
    loss_sum = 0.0
    for target_chunk, logits in iter_prediction_chunks(
        model, seed_context, validation_data, chunk_size
    ):
        targets = torch.from_numpy(
            np.frombuffer(target_chunk, dtype=np.uint8).astype(np.int64)
        )
        loss_sum += float(
            F.cross_entropy(logits, targets, reduction="sum").item()
        )
    return loss_sum
