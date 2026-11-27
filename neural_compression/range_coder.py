import bisect
from typing import Sequence

import numpy as np
import torch

from .constants import (
    CODE_TOP,
    CODE_BITS,
    HALF,
    P_MIN,
    QUARTER,
    RANGE_TOTAL,
    THREE_QUARTERS,
    VOCAB_SIZE,
)


class BitWriter:
    """Pack most-significant-bit-first arithmetic coder output."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.buffer = 0
        self.bit_count = 0

    def write_bit(self, bit: int) -> None:
        self.buffer = (self.buffer << 1) | bit
        self.bit_count += 1
        if self.bit_count == 8:
            self.data.append(self.buffer)
            self.buffer = 0
            self.bit_count = 0

    def finish(self) -> bytes:
        if self.bit_count:
            self.data.append(self.buffer << (8 - self.bit_count))
            self.buffer = 0
            self.bit_count = 0
        return bytes(self.data)


class BitReader:
    """Read most-significant-bit-first bits; pad exhausted input with zeroes."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.bit_position = 0

    def read_bit(self) -> int:
        if self.bit_position >= len(self.data) * 8:
            return 0
        byte = self.data[self.bit_position >> 3]
        shift = 7 - (self.bit_position & 7)
        self.bit_position += 1
        return (byte >> shift) & 1


class RangeEncoder:
    """Integer arithmetic encoder using a 32-bit inclusive interval."""

    def __init__(self) -> None:
        self.low = 0
        self.high = CODE_TOP
        self.pending_bits = 0
        self.writer = BitWriter()

    def _emit_with_pending(self, bit: int) -> None:
        self.writer.write_bit(bit)
        follow_bit = 1 - bit
        while self.pending_bits:
            self.writer.write_bit(follow_bit)
            self.pending_bits -= 1

    def encode(self, symbol: int, cumulative: Sequence[int]) -> None:
        total = int(cumulative[-1])
        interval = self.high - self.low + 1
        old_low = self.low
        self.high = old_low + (interval * int(cumulative[symbol + 1]) // total) - 1
        self.low = old_low + (interval * int(cumulative[symbol]) // total)

        while True:
            if self.high < HALF:
                self._emit_with_pending(0)
            elif self.low >= HALF:
                self._emit_with_pending(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTERS:
                self.pending_bits += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low = (self.low << 1) & CODE_TOP
            self.high = ((self.high << 1) & CODE_TOP) | 1

    def finish(self) -> bytes:
        self.pending_bits += 1
        self._emit_with_pending(0 if self.low < QUARTER else 1)
        return self.writer.finish()


class RangeDecoder:
    """Matching integer arithmetic decoder."""

    def __init__(self, data: bytes) -> None:
        self.reader = BitReader(data)
        self.low = 0
        self.high = CODE_TOP
        self.code = 0
        for _ in range(CODE_BITS):
            self.code = (self.code << 1) | self.reader.read_bit()

    def decode(self, cumulative: Sequence[int]) -> int:
        total = int(cumulative[-1])
        interval = self.high - self.low + 1
        scaled = ((self.code - self.low + 1) * total - 1) // interval
        symbol = bisect.bisect_right(cumulative, scaled) - 1

        old_low = self.low
        self.high = old_low + (interval * int(cumulative[symbol + 1]) // total) - 1
        self.low = old_low + (interval * int(cumulative[symbol]) // total)

        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.code -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTERS:
                self.low -= QUARTER
                self.high -= QUARTER
                self.code -= QUARTER
            else:
                break
            self.low = (self.low << 1) & CODE_TOP
            self.high = ((self.high << 1) & CODE_TOP) | 1
            self.code = ((self.code << 1) & CODE_TOP) | self.reader.read_bit()
        return symbol


def probabilities_to_cumulative(
    probabilities: Sequence[float], total: int = RANGE_TOTAL
) -> list[int]:
    """Quantize probabilities into a CDF with a positive count per byte."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (VOCAB_SIZE,):
        raise ValueError(f"Expected {VOCAB_SIZE} probabilities, got {probs.shape}")
    if total < VOCAB_SIZE:
        raise ValueError("Range total must be at least the vocabulary size")

    probs = np.maximum(probs, P_MIN)
    probs /= probs.sum()
    remaining = total - VOCAB_SIZE
    scaled = probs * remaining
    base = np.floor(scaled).astype(np.int64)
    frequencies = base + 1
    leftover = total - int(frequencies.sum())
    if leftover:
        order = np.argsort(scaled - base)[::-1]
        frequencies[order[:leftover]] += 1

    cumulative = np.empty(VOCAB_SIZE + 1, dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(frequencies, out=cumulative[1:])
    return cumulative.tolist()


def logits_to_cumulative(logits: torch.Tensor) -> list[int]:
    probabilities = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return probabilities_to_cumulative(probabilities)
