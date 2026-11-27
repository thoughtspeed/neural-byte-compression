import argparse
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from neural_compression.cli import validate_compression_output_paths


class CompressionOutputPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = argparse.ArgumentParser()

    def validate_paths(
        self, output: Path, model: Path, source: Path | None, mode: str
    ) -> None:
        args = SimpleNamespace(mode=mode, output=output, model_path=model)
        validate_compression_output_paths(self.parser, args, source)

    def test_rejects_output_equal_to_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.bin"
            source.write_bytes(b"keep this input")

            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.validate_paths(
                        source, Path(directory) / "model.pt", source, "fast"
                    )

            self.assertEqual(source.read_bytes(), b"keep this input")

    def test_rejects_output_equal_to_model_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.pt"

            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.validate_paths(
                        model, model, Path(directory) / "input.bin", "streaming"
                    )

    def test_rejects_streaming_output_equal_to_input_in_both_mode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "archive.streaming"
            output = Path(directory) / "archive"

            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.validate_paths(
                        output, Path(directory) / "model.pt", source, "both"
                    )

    def test_allows_distinct_output_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.validate_paths(
                root / "archive",
                root / "model.pt",
                root / "input.bin",
                "both",
            )


if __name__ == "__main__":
    unittest.main()
