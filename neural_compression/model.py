import argparse
import tempfile
from pathlib import Path

import torch
from torch import nn

from .constants import VOCAB_SIZE


class ByteGRU(nn.Module):
    """Embedding -> one-layer GRU -> byte logits."""

    def __init__(self, embedding_dim: int = 32, hidden_size: int = 128) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, embedding_dim)
        self.gru = nn.GRU(embedding_dim, hidden_size, num_layers=1, batch_first=True)
        self.output = nn.Linear(hidden_size, VOCAB_SIZE)

    def forward(
        self, byte_ids: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(byte_ids)
        features, hidden = self.gru(embedded, hidden)
        return self.output(features), hidden

    def step(
        self, byte_value: int, hidden: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Consume one byte and return logits for the next byte."""
        byte_ids = torch.tensor([[byte_value]], dtype=torch.long)
        logits, hidden = self.forward(byte_ids, hidden)
        return logits[0, 0], hidden


def save_model_checkpoint(
    model: ByteGRU, checkpoint_path: Path, args: argparse.Namespace
) -> None:
    checkpoint_path = checkpoint_path.expanduser()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 1,
        "embedding_dim": args.embedding_dim,
        "hidden_size": args.hidden_size,
        "state_dict": model.state_dict(),
    }

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=checkpoint_path.parent,
            prefix=checkpoint_path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(checkpoint_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_model_checkpoint(
    model: ByteGRU, checkpoint_path: Path, args: argparse.Namespace
) -> None:
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError(f"Unsupported model checkpoint format: {checkpoint_path}")
    expected_config = {
        "embedding_dim": args.embedding_dim,
        "hidden_size": args.hidden_size,
    }
    actual_config = {
        key: checkpoint.get(key) for key in expected_config
    }
    if actual_config != expected_config:
        raise ValueError(
            f"Checkpoint model dimensions {actual_config} do not match "
            f"requested dimensions {expected_config}: {checkpoint_path}"
        )
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint has no valid model state: {checkpoint_path}")
    model.load_state_dict(state_dict)
    model.eval()
