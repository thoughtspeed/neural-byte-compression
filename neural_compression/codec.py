from typing import Iterator

import torch

from .model import ByteGRU
from .range_coder import RangeDecoder, RangeEncoder, logits_to_cumulative


def iter_online_predictions(
    model: ByteGRU,
    seed_context: bytes,
    target_data: bytes,
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield each target byte with the causal logits used to encode it."""
    if not seed_context:
        raise ValueError("A non-empty seed context is required")
    hidden: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    with torch.inference_mode():
        for byte_value in seed_context:
            logits, hidden = model.step(byte_value, hidden)
        if logits is None:
            raise RuntimeError("Seed context did not initialize the model")

        for symbol in target_data:
            yield symbol, logits
            logits, hidden = model.step(symbol, hidden)


def iter_online_prediction_chunks(
    model: ByteGRU,
    seed_context: bytes,
    target_data: bytes,
    chunk_size: int,
) -> Iterator[tuple[bytes, torch.Tensor]]:
    """Group causal bytewise predictions into chunks for compression metrics."""
    predictions = iter_online_predictions(model, seed_context, target_data)
    for offset in range(0, len(target_data), chunk_size):
        target_chunk = target_data[offset : offset + chunk_size]
        chunk_logits = [next(predictions)[1] for _ in target_chunk]
        yield target_chunk, torch.stack(chunk_logits)


def fast_chunked_compress(
    model: ByteGRU, seed_context: bytes, target_data: bytes, chunk_size: int
) -> bytes:
    """Compress in chunks while preserving decoder-identical causal predictions."""
    model.eval()
    encoder = RangeEncoder()
    for target_chunk, logits in iter_online_prediction_chunks(
        model, seed_context, target_data, chunk_size
    ):
        for symbol, row in zip(target_chunk, logits):
            encoder.encode(symbol, logits_to_cumulative(row))
    return encoder.finish()


def streaming_compress(model: ByteGRU, seed_context: bytes, data: bytes) -> bytes:
    """Encode byte-by-byte, updating the GRU only with already-known bytes."""
    model.eval()
    encoder = RangeEncoder()
    for symbol, logits in iter_online_predictions(model, seed_context, data):
        encoder.encode(symbol, logits_to_cumulative(logits))
    return encoder.finish()


def streaming_decompress(
    model: ByteGRU, seed_context: bytes, payload: bytes, output_length: int
) -> bytes:
    """Decode byte-by-byte using only the shared seed and decoded history."""
    if not seed_context:
        raise ValueError("A non-empty seed context is required")
    model.eval()
    decoder = RangeDecoder(payload)
    decoded = bytearray()
    with torch.inference_mode():
        hidden: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        for byte_value in seed_context:
            logits, hidden = model.step(byte_value, hidden)
        if logits is None:
            raise RuntimeError("Seed context did not initialize the model")
        for _ in range(output_length):
            symbol = decoder.decode(logits_to_cumulative(logits))
            decoded.append(symbol)
            logits, hidden = model.step(symbol, hidden)
    return bytes(decoded)
