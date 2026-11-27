import argparse
import hashlib
import time
from pathlib import Path

from .archive import (
    decode_compressed_archive,
    read_compressed_archive,
    write_compressed_archive,
)
from .codec import fast_chunked_compress, streaming_compress, streaming_decompress
from .constants import LN_2
from .data import (
    configure_determinism,
    load_data,
    make_unigram_probabilities,
    resolve_default_enwik_path,
    unigram_validation_bpb,
)
from .model import ByteGRU, load_model_checkpoint, save_model_checkpoint
from .training import evaluate_validation_nats, train_model


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and test a small byte-level GRU with integer range coding."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        type=Path,
        help="optional local text/XML file (defaults to local enwik8, then synthetic text)",
    )
    parser.add_argument("--max-bytes", type=int, default=1_000_000)
    parser.add_argument("--train-fraction", type=float, default=0.9)
    parser.add_argument(
        "--compress-all",
        action="store_true",
        help="range-code all selected input bytes instead of only the validation split",
    )
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--seed-bytes", type=int, default=64)
    parser.add_argument("--stream-bytes", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--decode",
        type=Path,
        help="decode a compressed archive instead of training/compressing",
    )
    parser.add_argument(
        "--decoded-output",
        type=Path,
        default=Path("enwik8_recreated.txt"),
        help="output path for decoded bytes",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("model") / "neural_byte_model.pt",
        help="model checkpoint to reuse or create",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "streaming", "both"),
        default="both",
        help="fast: chunked full-validation test; streaming: bytewise round-trip",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("compressed") / "enwik8_compressed",
        help="compressed archive path",
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    positive = (
        "max_bytes",
        "sequence_length",
        "batch_size",
        "epochs",
        "steps_per_epoch",
        "chunk_size",
        "seed_bytes",
        "stream_bytes",
    )
    for name in positive:
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0.0 < args.train_fraction < 1.0:
        parser.error("--train-fraction must be between 0 and 1")
    if args.embedding_dim < 1 or args.hidden_size < 1:
        parser.error("--embedding-dim and --hidden-size must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.compress_all and args.mode == "streaming":
        parser.error("--compress-all requires --mode fast or --mode both")


def stream_output_path(output_path: Path, mode: str) -> Path:
    if mode == "both":
        return output_path.with_name(
            f"{output_path.stem}.streaming{output_path.suffix}"
        )
    return output_path


def validate_compression_output_paths(
    parser: argparse.ArgumentParser, args: argparse.Namespace, source_path: Path | None
) -> None:
    output_paths = []
    if args.mode in ("fast", "both"):
        output_paths.append(args.output)
    if args.mode in ("streaming", "both"):
        output_paths.append(stream_output_path(args.output, args.mode))

    protected_paths = [("model checkpoint", args.model_path)]
    if source_path is not None:
        protected_paths.append(("input file", source_path))

    for output_path in output_paths:
        resolved_output = output_path.expanduser().resolve()
        for description, protected_path in protected_paths:
            if resolved_output == protected_path.expanduser().resolve():
                parser.error(
                    f"Output path '{output_path}' would overwrite the {description} "
                    f"'{protected_path}'. Choose a different --output path."
                )


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    configure_determinism(args.seed)

    if args.decode is not None:
        started = time.perf_counter()
        decode_compressed_archive(
            args.decode, args.decoded_output, args.model_path, args
        )
        print(f"Decode completed in {time.perf_counter() - started:.2f} seconds.")
        return

    source_path = args.input_path
    if source_path is None:
        source_path = resolve_default_enwik_path()
    validate_compression_output_paths(parser, args, source_path)

    data = load_data(args.input_path, args.max_bytes)
    if len(data) < 3:
        raise ValueError("The selected input must contain at least three bytes")
    split = int(len(data) * args.train_fraction)
    split = min(max(split, 2), len(data) - 1)
    train_data = data[:split]
    validation_data = data[split:]
    seed_context = train_data[-min(args.seed_bytes, len(train_data)) :]

    print(
        f"Data: {len(data)} bytes; train={len(train_data)}; "
        f"validation={len(validation_data)}; seed={len(seed_context)}"
    )
    print("Uniform baseline: 8.0000 bpb")
    unigram_probabilities = make_unigram_probabilities(train_data)
    print(
        "Empirical unigram baseline "
        f"(train-estimated, validation): "
        f"{unigram_validation_bpb(validation_data, unigram_probabilities):.4f} bpb"
    )

    model = ByteGRU(args.embedding_dim, args.hidden_size)
    model_path = args.model_path.expanduser()
    if model_path.exists():
        if not model_path.is_file():
            raise ValueError(f"Model checkpoint path is not a file: {model_path}")
        load_model_checkpoint(model, model_path, args)
        print(f"Loaded trained model from: {model_path}; skipping training.")
        final_validation_nats = None
        if args.mode in ("fast", "both"):
            final_validation_nats = evaluate_validation_nats(
                model, seed_context, validation_data, args.chunk_size
            )
    else:
        final_validation_nats = train_model(
            model, train_data, validation_data, seed_context, args
        )
        save_model_checkpoint(model, model_path, args)
        print(f"Saved trained model to: {model_path}")

    if args.mode in ("fast", "both"):
        compression_data = data if args.compress_all else validation_data
        compression_label = "complete input" if args.compress_all else "validation split"
        started = time.perf_counter()
        fast_payload = fast_chunked_compress(
            model, seed_context, compression_data, args.chunk_size
        )
        archive_size = write_compressed_archive(
            args.output, compression_data, seed_context, fast_payload
        )
        fast_bpb = archive_size * 8.0 / len(compression_data)
        if final_validation_nats is None:
            raise RuntimeError("Validation loss was not calculated for fast compression")
        print(
            f"Fast chunked compression ({compression_label}, "
            f"{len(compression_data)} input bytes): {archive_size} bytes total "
            f"({len(fast_payload)} range-coded payload bytes), "
            f"{fast_bpb:.4f} effective bpb; "
            f"validation_model_cross_entropy="
            f"{final_validation_nats / len(validation_data) / LN_2:.4f} bpb; "
            f"seconds={time.perf_counter() - started:.2f}; "
            f"payload={args.output}"
        )

    if args.mode in ("streaming", "both"):
        stream_data = validation_data[: args.stream_bytes]
        started = time.perf_counter()
        stream_payload = streaming_compress(model, seed_context, stream_data)
        stream_output = stream_output_path(args.output, args.mode)
        stream_archive_size = write_compressed_archive(
            stream_output, stream_data, seed_context, stream_payload
        )
        archived_seed, archived_length, expected_digest, archived_payload = (
            read_compressed_archive(stream_output)
        )
        decoded = streaming_decompress(
            model, archived_seed, archived_payload, archived_length
        )
        original_sha = hashlib.sha256(stream_data).hexdigest()
        decoded_sha = hashlib.sha256(decoded).hexdigest()
        matched = (
            decoded == stream_data
            and decoded_sha == original_sha
            and hashlib.sha256(decoded).digest() == expected_digest
        )
        stream_bpb = stream_archive_size * 8.0 / len(stream_data)
        print(
            f"Streaming round-trip: input={len(stream_data)} bytes, "
            f"compressed={stream_archive_size} bytes total "
            f"({len(stream_payload)} range-coded payload bytes), "
            f"effective_bpb={stream_bpb:.4f}; "
            f"seconds={time.perf_counter() - started:.2f}"
        )
        print(
            f"SHA-256 original={original_sha}; decoded={decoded_sha}; "
            f"round_trip={'PASS' if matched else 'FAIL'}; payload={stream_output}"
        )
        if not matched:
            raise RuntimeError("Streaming decompression did not reproduce the input bytes")


if __name__ == "__main__":
    main()
