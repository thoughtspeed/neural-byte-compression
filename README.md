# Neural byte-compression prototype

[`neural_byte_compression.py`](./neural_byte_compression.py) is a local experiment in byte-level next-byte prediction and lossless range coding. It uses a 256-byte vocabulary and a small PyTorch model:

`Embedding(256 → D) → one-layer GRU(D → H) → Linear(H → 256)`

The script reports cross-entropy in bits per byte (BPB), compares against a uniform 8.0-BPB baseline and an empirical training-set unigram baseline, then measures actual range-coded payload size. It also checks streaming decompression byte-for-byte and compares SHA-256 hashes.

## Neural architecture

The model is an autoregressive, byte-level next-symbol predictor. Each input byte is an integer from `0` to `255`; the embedding maps it to a 32-dimensional vector, a single unidirectional GRU with 128 hidden units processes the sequence, and a linear layer produces 256 logits for the next byte. Softmax converts those logits to probabilities for range coding.

The default dimensions are configurable with `--embedding-dim` (`D`, default `32`) and `--hidden-size` (`H`, default `128`). Training uses shifted input/target sequences: the bytes seen so far predict the following byte.

## Code layout

- `neural_byte_compression.py`: backward-compatible command-line entry point.
- `neural_compression/cli.py`: argument parsing and workflow orchestration.
- `neural_compression/data.py`: source loading, deterministic setup, and unigram baseline.
- `neural_compression/model.py` and `training.py`: GRU model, checkpoints, and training/evaluation.
- `neural_compression/range_coder.py` and `codec.py`: arithmetic coding and model-driven byte coding.
- `neural_compression/archive.py`: archive metadata, checksums, and decoding.
- `neural_compression/constants.py`: shared format and model constants.

## Requirements

- Python 3.10 or newer
- PyTorch
- NumPy

Install the project and its dependencies from the repository root:

```powershell
python -m pip install .
```

## Run

After installation, run with default settings:

```powershell
neural-byte-compression
```

You can also run the backward-compatible script from the repository root:

```powershell
python neural_byte_compression.py
```

With no input path, the script looks for `data/enwik8` in the project root. If it cannot find enwik8, it uses generated XML-like sample text. By default, it processes the first **1,000,000 bytes** of the selected source.

To process the full 100,000,000-byte enwik8 source:

```powershell
python neural_byte_compression.py --max-bytes 100000000 --compress-all
```

`--max-bytes` controls how much input is read. Without `--compress-all`, only the validation split is archived; with it, the fast archive contains every selected input byte. The training/validation split is still used for training and model-quality metrics.

To use another local file:

```powershell
python neural_byte_compression.py "C:\data\sample.xml" --max-bytes 1000000
```

The default 90/10 split uses the first 90% of the selected bytes for training and the last 10% for validation. Training defaults to 2 epochs with 100 steps per epoch. For a faster smoke run:

```powershell
python neural_byte_compression.py --max-bytes 10000 --epochs 1 --steps-per-epoch 5
```

## Model checkpoint

The first run trains the model and saves its weights to `model/neural_byte_model.pt`. Later runs load that checkpoint and skip training, including when using `--compress-all`; retraining is not required. Use `--model-path` to choose another location:

```powershell
python neural_byte_compression.py --model-path model/enwik8-gru.pt
```

The checkpoint stores the model weights and dimensions. Those dimensions must match `--embedding-dim` and `--hidden-size`; a mismatch is reported instead of silently retraining. To train a fresh model, remove or rename the checkpoint, or choose a new `--model-path`.

## Decode a compressed archive

The compressed archive stores the decoded byte count, seed context, and SHA-256 checksum alongside the range-coded bytes. Decode it with the matching model checkpoint; the original input file is not needed:

```powershell
python neural_byte_compression.py --decode compressed/enwik8_compressed --model-path model/neural_byte_model.pt --decoded-output enwik8_recreated.txt
```

The output is written as bytes so the reconstruction is exact, including whitespace and line endings. A checksum mismatch is reported rather than writing an unverified output. The archive does not contain the model weights, so keep the matching `model/neural_byte_model.pt` checkpoint.

## VS Code

Add a launch configuration to `.vscode/launch.json` to pass CLI arguments when running or debugging:

```json
{
  "name": "Neural byte compression (full enwik8)",
  "type": "debugpy",
  "request": "launch",
  "program": "${workspaceFolder}/neural_byte_compression.py",
  "args": ["--max-bytes", "100000000"],
  "console": "integratedTerminal"
}
```

Select the configuration in **Run and Debug** and press **F5**.

## Options and outputs

Run `python neural_byte_compression.py --help` for the complete option list. Common options:

- `--max-bytes`: maximum source prefix to read (default `1000000`).
- `--train-fraction`: fraction used for training (default `0.9`).
- `--compress-all`: archive all selected input bytes instead of only the validation split.
- `--embedding-dim`, `--hidden-size`: model dimensions (defaults `32`, `128`).
- `--epochs`, `--steps-per-epoch`, `--batch-size`, `--sequence-length`: training controls.
- `--model-path`: model checkpoint to load or create (default `model/neural_byte_model.pt`).
- `--decode`: decode an archive instead of training or compressing.
- `--decoded-output`: decoded output path (default `enwik8_recreated.txt`).
- `--mode`: `fast`, `streaming`, or `both` (default `both`).
- `--stream-bytes`: validation prefix used for the streaming round-trip (default `4096`).
- `--output`: compressed archive path (default `compressed/enwik8_compressed`). In the default `both` mode, this is the fast-coded validation archive; the streaming sample is written to `compressed/enwik8_compressed.streaming`. The `compressed` directory is created automatically.

The script logs training BPB and timing, validation BPB, compressed size and effective BPB, streaming SHA-256 round-trip status, and elapsed time for archive decoding.

**Important:** by default, the fast archive covers only the validation split. With `--compress-all`, it covers all selected input bytes. The archive includes the seed context, decoded length, and checksum, but not the trained model. Keep the matching checkpoint with it. Results measure the neural model's conditional-coding efficiency for experimentation.