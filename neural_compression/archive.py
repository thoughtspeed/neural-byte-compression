import argparse
import hashlib
from pathlib import Path

from .codec import streaming_decompress
from .constants import ARCHIVE_HEADER, ARCHIVE_MAGIC
from .model import ByteGRU, load_model_checkpoint


def write_compressed_archive(
    path: Path, source_data: bytes, seed_context: bytes, payload: bytes
) -> int:
    """Write range-coded data with the context and metadata needed to decode it."""
    if not seed_context:
        raise ValueError("A non-empty seed context is required")
    if len(source_data) > 0xFFFFFFFF or len(seed_context) > 0xFFFFFFFF:
        raise ValueError("Archive source and seed context must fit in 32-bit lengths")
    header = ARCHIVE_HEADER.pack(
        ARCHIVE_MAGIC,
        len(source_data),
        len(seed_context),
        hashlib.sha256(source_data).digest(),
    )
    archive = header + seed_context + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(archive)
    return len(archive)


def read_compressed_archive(path: Path) -> tuple[bytes, int, bytes, bytes]:
    """Read archive seed, decoded length, checksum, and range-coded payload."""
    archive = path.read_bytes()
    if len(archive) < ARCHIVE_HEADER.size:
        raise ValueError(f"Compressed archive is truncated: {path}")
    magic, output_length, seed_length, expected_digest = ARCHIVE_HEADER.unpack_from(archive)
    if magic != ARCHIVE_MAGIC:
        raise ValueError(f"Unsupported compressed archive format: {path}")
    payload_start = ARCHIVE_HEADER.size + seed_length
    if output_length < 1 or seed_length < 1 or payload_start >= len(archive):
        raise ValueError(f"Invalid compressed archive lengths: {path}")
    seed_context = archive[ARCHIVE_HEADER.size : payload_start]
    payload = archive[payload_start:]
    return seed_context, output_length, expected_digest, payload


def decode_compressed_archive(
    archive_path: Path,
    output_path: Path,
    model_path: Path,
    args: argparse.Namespace,
) -> None:
    """Decode an archive and write its exact original bytes."""
    archive_path = archive_path.expanduser()
    output_path = output_path.expanduser()
    model_path = model_path.expanduser()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Compressed archive not found: {archive_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if output_path.resolve() in (archive_path.resolve(), model_path.resolve()):
        raise ValueError("Decoded output must not overwrite the archive or model checkpoint")

    seed_context, output_length, expected_digest, payload = read_compressed_archive(
        archive_path
    )
    model = ByteGRU(args.embedding_dim, args.hidden_size)
    load_model_checkpoint(model, model_path, args)
    decoded = streaming_decompress(model, seed_context, payload, output_length)
    actual_digest = hashlib.sha256(decoded).digest()
    if actual_digest != expected_digest:
        raise ValueError(
            "Decoded bytes do not match the archive checksum; verify the model checkpoint."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(decoded)
    print(
        f"Decoded {len(decoded)} bytes to {output_path}; "
        f"SHA-256={actual_digest.hex()}; checksum=PASS"
    )
