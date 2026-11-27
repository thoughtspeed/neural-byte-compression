from pathlib import Path

import numpy as np
import torch

from .constants import P_MIN, VOCAB_SIZE


def generate_sample_text(size: int) -> bytes:
    """Generate deterministic XML-like text when no input file is provided."""
    output = bytearray()
    index = 0
    while len(output) < size:
        block = (
            f'<record id="{index}" category="{index % 7}">\n'
            f"  <title>Sample document {index % 19}</title>\n"
            f"  <text>The quick brown fox visits record {index}. "
            "Repeated context makes this a useful compression sample.</text>\n"
            "</record>\n"
        ).encode("utf-8")
        output.extend(block)
        index += 1
    return bytes(output[:size])


def resolve_default_enwik_path() -> Path | None:
    """Find the local enwik8 source without requiring a CLI argument."""
    project_root = Path(__file__).resolve().parent.parent
    candidates = (
        project_root / "src/main/resources/data/enwik8",
        Path("src/main/resources/data/enwik8"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_data(input_path: Path | None, max_bytes: int) -> bytes:
    path = input_path
    if path is None:
        path = resolve_default_enwik_path()
        if path is not None:
            print(f"No input file supplied; using local source: {path}")
        else:
            print(
                "No input file supplied and enwik8 was not found; "
                "using generated XML-like sample text."
            )
            return generate_sample_text(max_bytes)
    path = path.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("rb") as source:
        data = source.read(max_bytes)
    if not data:
        raise ValueError(f"Input file is empty or unreadable: {input_path}")
    return data


def configure_determinism(seed: int) -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def make_unigram_probabilities(data: bytes) -> np.ndarray:
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=VOCAB_SIZE)
    probabilities = counts.astype(np.float64) / len(data)
    probabilities = np.maximum(probabilities, P_MIN)
    probabilities /= probabilities.sum()
    return probabilities


def unigram_validation_bpb(data: bytes, probabilities: np.ndarray) -> float:
    byte_values = np.frombuffer(data, dtype=np.uint8)
    return float(-np.log2(probabilities[byte_values]).mean())
