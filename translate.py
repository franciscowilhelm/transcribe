#!/usr/bin/env python3
"""
Translate text and SRT subtitle files with Hugging Face NLLB models.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import textwrap
from typing import Callable, Iterable


DEFAULT_MODEL = "facebook/nllb-200-distilled-1.3B"
DEFAULT_SRC_LANG = "deu_Latn"
DEFAULT_TGT_LANG = "eng_Latn"
DEFAULT_SRT_WRAP_WIDTH = 42


@dataclass(frozen=True)
class SrtCue:
    index: str
    timestamp: str
    text: str


def normalize_line_endings(content: str) -> str:
    """Normalize text files to LF line endings and remove a UTF-8 BOM."""
    return content.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")


def parse_srt(content: str) -> list[SrtCue]:
    """Parse SRT content into cues, failing on malformed blocks."""
    normalized = normalize_line_endings(content).strip()
    if not normalized:
        return []

    cues = []
    blocks = normalized.split("\n\n")
    for block_number, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        if len(lines) < 3:
            raise ValueError(f"Malformed SRT block {block_number}: expected index, timestamp, and text")

        index = lines[0].strip()
        timestamp = lines[1].strip()
        text_lines = [line.strip() for line in lines[2:]]
        text = " ".join(line for line in text_lines if line)

        if not index.isdigit():
            raise ValueError(f"Malformed SRT block {block_number}: invalid cue index '{lines[0]}'")
        if "-->" not in timestamp:
            raise ValueError(f"Malformed SRT block {block_number}: invalid timestamp line '{lines[1]}'")
        if not text:
            raise ValueError(f"Malformed SRT block {block_number}: missing cue text")

        cues.append(SrtCue(index=index, timestamp=timestamp, text=text))

    return cues


def wrap_subtitle_text(text: str, width: int = DEFAULT_SRT_WRAP_WIDTH) -> list[str]:
    """Wrap subtitle text to a readable width without splitting words."""
    if width <= 0:
        return [text]
    wrapped = textwrap.wrap(
        text,
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return wrapped or [text]


def render_srt(cues: list[SrtCue], translated_texts: list[str], wrap_width: int) -> str:
    """Render translated SRT while preserving cue indices and timestamps."""
    if len(cues) != len(translated_texts):
        raise ValueError("Cue count and translated text count do not match")

    blocks = []
    for cue, translated_text in zip(cues, translated_texts):
        text_lines = wrap_subtitle_text(translated_text.strip(), wrap_width)
        blocks.append("\n".join([cue.index, cue.timestamp, *text_lines]))

    return "\n\n".join(blocks) + ("\n" if blocks else "")


def translate_srt_content(
    content: str,
    translate_text: Callable[[str], str],
    wrap_width: int = DEFAULT_SRT_WRAP_WIDTH,
) -> str:
    """Translate SRT cue text independently while preserving cue structure."""
    cues = parse_srt(content)
    cue_texts = [cue.text for cue in cues]
    if hasattr(translate_text, "translate_many"):
        translated_texts = translate_text.translate_many(cue_texts)
    else:
        translated_texts = [translate_text(text) for text in cue_texts]
    return render_srt(cues, translated_texts, wrap_width)


def translate_text_blocks(content: str, translate_text: Callable[[str], str]) -> str:
    """Translate non-empty lines and preserve blank lines."""
    lines = normalize_line_endings(content).split("\n")

    non_empty_texts = [line.strip() for line in lines if line.strip()]
    if hasattr(translate_text, "translate_many"):
        translated_iter = iter(translate_text.translate_many(non_empty_texts))
    else:
        translated_iter = iter(translate_text(text) for text in non_empty_texts)

    translated_lines = [next(translated_iter) if line.strip() else "" for line in lines]
    return "\n".join(translated_lines)


def select_device_and_dtype(device: str, dtype: str):
    """Choose torch device and dtype for NLLB inference."""
    import torch

    if device in {"auto", "cuda"}:
        from hf_transcribe import warn_if_cuda_torch_missing

        warn_if_cuda_torch_missing()
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is false")
    if device not in {"cuda", "mps", "cpu"}:
        raise RuntimeError(f"Unsupported device '{device}'")

    if dtype == "auto":
        dtype = "float16" if device in {"cuda", "mps"} else "float32"

    torch_dtype = {
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(dtype)
    if torch_dtype is None:
        raise RuntimeError(f"Unsupported dtype '{dtype}'")

    return device, torch.device(device), dtype, torch_dtype


class NllbTranslator:
    """Small NLLB wrapper that does not depend on the removed translation pipeline."""

    def __init__(
        self,
        model_name: str,
        src_lang: str,
        tgt_lang: str,
        device: str,
        dtype: str,
        max_length: int,
        batch_size: int,
    ):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if batch_size < 1:
            raise ValueError("--batch-size must be at least 1")

        self.torch = torch
        self.max_length = max_length
        self.batch_size = batch_size

        device_label, torch_device, dtype_label, torch_dtype = select_device_and_dtype(device, dtype)
        self.device = torch_device

        print(f"Model: {model_name}", file=sys.stderr)
        print(f"Languages: {src_lang} -> {tgt_lang}", file=sys.stderr)
        print(f"Device: {device_label}", file=sys.stderr)
        print(f"Dtype: {dtype_label}", file=sys.stderr)
        print(f"Batch size: {batch_size}", file=sys.stderr)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang=src_lang)
        self.model = self._load_model(AutoModelForSeq2SeqLM, model_name, torch_dtype)
        self.model.to(self.device)
        self.model.eval()

        self.target_lang_id = self.tokenizer.convert_tokens_to_ids(tgt_lang)
        if self.target_lang_id is None or self.target_lang_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Unknown NLLB target language code: {tgt_lang}")

    @staticmethod
    def _load_model(model_cls, model_name: str, torch_dtype):
        try:
            return model_cls.from_pretrained(model_name, dtype=torch_dtype)
        except TypeError:
            return model_cls.from_pretrained(model_name, torch_dtype=torch_dtype)

    def __call__(self, text: str) -> str:
        return self.translate_many([text])[0]

    def translate_many(self, texts: Iterable[str]) -> list[str]:
        texts = list(texts)
        if not texts:
            return []

        results = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}

            with self.torch.inference_mode():
                generated_tokens = self.model.generate(
                    **inputs,
                    forced_bos_token_id=self.target_lang_id,
                    max_length=self.max_length,
                )

            results.extend(
                text.strip()
                for text in self.tokenizer.batch_decode(
                    generated_tokens,
                    skip_special_tokens=True,
                )
            )

        return results


def build_translator(
    model_name: str,
    src_lang: str,
    tgt_lang: str,
    device: str,
    dtype: str,
    max_length: int,
    batch_size: int,
):
    """Build a callable NLLB translator."""
    return NllbTranslator(
        model_name=model_name,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        device=device,
        dtype=dtype,
        max_length=max_length,
        batch_size=batch_size,
    )


def read_input(args: argparse.Namespace) -> tuple[str, str | None]:
    """Read direct text or file input."""
    if args.text and args.input:
        raise ValueError("Provide either positional text or --input, not both")
    if not args.text and not args.input:
        raise ValueError("Provide positional text or --input PATH")

    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            raise ValueError(f"Input file not found: {input_path}")
        return input_path.read_text(encoding="utf-8"), input_path.suffix.lower()

    return args.text, None


def write_output(content: str, output_path: str | None):
    """Write translated output to stdout or a file."""
    if output_path:
        Path(output_path).write_text(content, encoding="utf-8")
    else:
        print(content)


def main():
    parser = argparse.ArgumentParser(
        description="Translate text or SRT subtitles using facebook/nllb-200-distilled-1.3B"
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to translate. Use --input for files.",
    )
    parser.add_argument(
        "--input",
        help="Input text or .srt file",
    )
    parser.add_argument(
        "--output",
        help="Output file. Defaults to stdout.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Translation model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--src-lang",
        default=DEFAULT_SRC_LANG,
        help=f"NLLB source language code (default: {DEFAULT_SRC_LANG})",
    )
    parser.add_argument(
        "--tgt-lang",
        default=DEFAULT_TGT_LANG,
        help=f"NLLB target language code (default: {DEFAULT_TGT_LANG})",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Inference device: auto, cuda, mps, or cpu (default: auto)",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "float32"],
        help="Inference dtype: auto, float16, or float32 (default: auto)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum generated token length per translation call (default: 512)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of text blocks or SRT cues to translate per model call (default: 4)",
    )
    parser.add_argument(
        "--srt-wrap-width",
        type=int,
        default=DEFAULT_SRT_WRAP_WIDTH,
        help=f"Wrap translated SRT cue text at this width; use 0 to disable (default: {DEFAULT_SRT_WRAP_WIDTH})",
    )

    args = parser.parse_args()

    try:
        content, suffix = read_input(args)
        translate_text = build_translator(
            model_name=args.model,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang,
            device=args.device,
            dtype=args.dtype,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )

        if suffix == ".srt":
            translated = translate_srt_content(content, translate_text, args.srt_wrap_width)
        elif suffix:
            translated = translate_text_blocks(content, translate_text)
        else:
            translated = translate_text(content)

        write_output(translated, args.output)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
