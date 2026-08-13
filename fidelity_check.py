#!/usr/bin/env python3
"""Compare transcription backends on identical audio, using CPU fp32 as truth.

The Flix Swiss German checkpoint is published in bf16, and the Intel Xe-LPG
iGPU supports neither bf16 arithmetic nor bf16 conversion. Running it on the
iGPU therefore forces a precision change. This measures what that costs.

CPU fp32 is the reference. Every other configuration is scored by how far its
transcript drifts from that reference, which is far more sensitive than
scoring against a short ground-truth transcript. When per-clip references are
available they are scored too, but drift-from-fp32 is the number that decides
whether the iGPU is safe for this workload.

See mds/OPEN_POINTS.md section B.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from benchmark_swissdial import edit_distance, normalized_words
from hf_transcribe import SAMPLE_RATE, decode_audio, select_device, transcribe_chunks

FLIX_MODEL = "Flix-AI/flix-swissgerman-full"

# (label, device, dtype). CPU fp32 must stay first; it is the reference.
CONFIGURATIONS: dict[str, tuple[str, torch.dtype]] = {
    "cpu-fp32": ("cpu", torch.float32),
    "xpu-fp32": ("xpu", torch.float32),
    "xpu-fp16": ("xpu", torch.float16),
}
REFERENCE = "cpu-fp32"


@dataclass
class ClipResult:
    name: str
    seconds: float
    transcript: str
    elapsed: float


@dataclass
class ConfigResult:
    label: str
    device: str
    dtype: str
    load_seconds: float
    clips: list[ClipResult] = field(default_factory=list)
    error: str | None = None

    @property
    def audio_seconds(self) -> float:
        return sum(clip.seconds for clip in self.clips)

    @property
    def transcribe_seconds(self) -> float:
        return sum(clip.elapsed for clip in self.clips)

    @property
    def realtime_factor(self) -> float | None:
        """Processing time divided by audio duration; lower is faster."""
        if not self.audio_seconds:
            return None
        return self.transcribe_seconds / self.audio_seconds


def word_error_rate(reference: str, hypothesis: str) -> tuple[int, int, float | None]:
    """Return edits, reference length, and WER for two transcripts."""
    reference_words = normalized_words(reference)
    hypothesis_words = normalized_words(hypothesis)
    if not reference_words:
        return 0, 0, None
    edits = edit_distance(reference_words, hypothesis_words)
    return edits, len(reference_words), edits / len(reference_words)


def release(device: str) -> None:
    gc.collect()
    if device == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def run_configuration(
    label: str,
    device: str,
    dtype: torch.dtype,
    model_id: str,
    clips: list[tuple[str, Path]],
    chunk_seconds: float,
) -> ConfigResult:
    """Load the model once, then transcribe every clip with it."""
    print(f"\n=== {label} ===", flush=True)
    try:
        device, dtype = select_device(device, dtype)
    except ValueError as error:
        print(f"  skipped: {error}", flush=True)
        return ConfigResult(label, device, str(dtype), 0.0, error=str(error))

    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
    ).to(device)
    model.eval()
    load_seconds = time.perf_counter() - started
    print(f"  loaded in {load_seconds:.1f}s", flush=True)

    result = ConfigResult(label, device, str(dtype), load_seconds)
    try:
        for name, path in clips:
            audio = decode_audio(path)
            seconds = len(audio) / SAMPLE_RATE
            clip_started = time.perf_counter()
            transcript = transcribe_chunks(
                audio, processor, model, device, dtype, chunk_seconds
            )
            elapsed = time.perf_counter() - clip_started
            result.clips.append(ClipResult(name, seconds, transcript, elapsed))
            print(f"  {name}: {seconds:.1f}s audio in {elapsed:.1f}s", flush=True)
    except Exception as error:  # noqa: BLE001 - record and keep comparing
        result.error = f"{type(error).__name__}: {error}"
        print(f"  FAILED: {result.error}", flush=True)

    del model, processor
    release(device)
    return result


def run_configuration_isolated(
    label: str,
    model_id: str,
    inputs: list[Path],
    limit: int | None,
    chunk_seconds: float,
) -> ConfigResult:
    """Run one configuration in a fresh process.

    PyTorch's CPU allocator caches freed blocks rather than returning them to
    the OS, so loading several fp32 copies of a 1.55 B model in one process
    stacks ~6 GB per configuration and distorts the timings of whichever runs
    last. A separate process per configuration makes teardown unconditional.
    """
    handle, path = tempfile.mkstemp(suffix=".json", prefix="fidelity-")
    os.close(handle)
    result_path = Path(path)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        *[str(entry) for entry in inputs],
        "--worker", label,
        "--worker-output", str(result_path),
        "--model", model_id,
        "--chunk-seconds", str(chunk_seconds),
    ]
    if limit:
        command += ["--limit", str(limit)]

    try:
        completed = subprocess.run(command, check=False)
        if completed.returncode != 0 or not result_path.stat().st_size:
            device, dtype = CONFIGURATIONS[label]
            return ConfigResult(
                label, device, str(dtype), 0.0,
                error=f"worker exited with code {completed.returncode}",
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    finally:
        result_path.unlink(missing_ok=True)

    clips = [ClipResult(**clip) for clip in payload.pop("clips", [])]
    return ConfigResult(clips=clips, **payload)


def collect_clips(inputs: list[Path], limit: int | None) -> list[tuple[str, Path]]:
    clips: list[tuple[str, Path]] = []
    for entry in inputs:
        if entry.is_dir():
            for path in sorted(entry.rglob("*")):
                if path.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac", ".ogg"}:
                    clips.append((path.name, path))
        elif entry.is_file():
            clips.append((entry.name, entry))
    return clips[:limit] if limit else clips


def load_references(directory: Path | None, clips: list[tuple[str, Path]]) -> dict[str, str]:
    """Map clip names to ground-truth text from a directory of .txt files."""
    if directory is None or not directory.is_dir():
        return {}
    references: dict[str, str] = {}
    for name, path in clips:
        candidate = directory / f"{path.stem}.txt"
        if candidate.is_file():
            references[name] = candidate.read_text(encoding="utf-8").strip()
    return references


def report(results: list[ConfigResult], references: dict[str, str]) -> None:
    reference_result = next(
        (r for r in results if r.label == REFERENCE and r.clips and not r.error), None
    )
    reference_text = (
        {clip.name: clip.transcript for clip in reference_result.clips}
        if reference_result
        else {}
    )

    print("\n" + "=" * 78)
    print("SPEED")
    print("=" * 78)
    print(
        "Whisper pads every input to a full 30 s window, so per-window cost is the\n"
        "comparable figure. Short clips make raw RTF look far worse than it is on\n"
        "real audio. The first window also pays one-off GPU kernel compilation.\n"
    )
    print(
        f"{'config':<14}{'load':>8}{'1st window':>12}{'steady/win':>12}"
        f"{'RTF':>8}{'xRT':>7}{'per 1h':>9}"
    )
    for result in results:
        if not result.clips:
            print(f"{result.label:<14}{'(skipped or failed)':>28}")
            continue
        first = result.clips[0].elapsed
        rest = [clip.elapsed for clip in result.clips[1:]]
        steady = sum(rest) / len(rest) if rest else first
        rtf = steady / 30.0
        print(
            f"{result.label:<14}{result.load_seconds:>7.1f}s{first:>11.1f}s"
            f"{steady:>11.2f}s{rtf:>8.3f}{1 / rtf:>6.1f}x{60 * rtf:>8.1f}m"
        )

    if reference_text:
        print("\n" + "=" * 78)
        print(f"DRIFT FROM {REFERENCE} (the fidelity question)")
        print("=" * 78)
        print(f"{'config':<14}{'edits':>8}{'ref words':>11}{'WER':>9}{'identical':>11}")
        for result in results:
            if result.label == REFERENCE or not result.clips:
                continue
            total_edits = total_words = identical = 0
            for clip in result.clips:
                if clip.name not in reference_text:
                    continue
                edits, words, _ = word_error_rate(reference_text[clip.name], clip.transcript)
                total_edits += edits
                total_words += words
                identical += int(
                    normalized_words(reference_text[clip.name])
                    == normalized_words(clip.transcript)
                )
            wer = total_edits / total_words if total_words else None
            wer_text = f"{100 * wer:.2f}%" if wer is not None else "-"
            print(
                f"{result.label:<14}{total_edits:>8}{total_words:>11}{wer_text:>9}"
                f"{identical:>7}/{len(result.clips)}"
            )

    if references:
        print("\n" + "=" * 78)
        print("WER vs GROUND TRUTH")
        print("=" * 78)
        print(f"{'config':<14}{'edits':>8}{'ref words':>11}{'WER':>9}")
        for result in results:
            if not result.clips:
                continue
            total_edits = total_words = 0
            for clip in result.clips:
                if clip.name not in references:
                    continue
                edits, words, _ = word_error_rate(references[clip.name], clip.transcript)
                total_edits += edits
                total_words += words
            if not total_words:
                continue
            print(
                f"{result.label:<14}{total_edits:>8}{total_words:>11}"
                f"{100 * total_edits / total_words:>8.2f}%"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="+", type=Path, help="Audio files or directories of audio"
    )
    parser.add_argument("--model", default=FLIX_MODEL)
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=list(CONFIGURATIONS),
        default=list(CONFIGURATIONS),
        help=f"Configurations to run; {REFERENCE} is the drift reference",
    )
    parser.add_argument("--limit", type=int, help="Use only the first N clips")
    parser.add_argument("--chunk-seconds", type=float, default=30.0)
    parser.add_argument(
        "--reference-dir",
        type=Path,
        help="Directory of <clip-stem>.txt ground-truth transcripts",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/fidelity.json"))
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run every config in this process (leaks allocator memory between configs)",
    )
    parser.add_argument("--worker", choices=list(CONFIGURATIONS), help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    clips = collect_clips(args.inputs, args.limit)
    if not clips:
        parser.error("no audio files found in the given inputs")

    if args.worker:
        result = run_configuration(
            args.worker,
            *CONFIGURATIONS[args.worker],
            args.model,
            clips,
            args.chunk_seconds,
        )
        args.worker_output.write_text(
            json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8"
        )
        return

    references = load_references(args.reference_dir, clips)

    total_audio = 0.0
    for _, path in clips:
        total_audio += len(decode_audio(path)) / SAMPLE_RATE
    print(f"{len(clips)} clips, {total_audio / 60:.1f} min of audio")
    print(f"model: {args.model}")
    print(f"configs: {', '.join(args.configs)}")
    if references:
        print(f"ground truth for {len(references)}/{len(clips)} clips")

    if args.in_process:
        results = [
            run_configuration(
                label, *CONFIGURATIONS[label], args.model, clips, args.chunk_seconds
            )
            for label in args.configs
        ]
    else:
        results = [
            run_configuration_isolated(
                label, args.model, args.inputs, args.limit, args.chunk_seconds
            )
            for label in args.configs
        ]
    report(results, references)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "chunk_seconds": args.chunk_seconds,
        "reference_config": REFERENCE,
        "clip_count": len(clips),
        "audio_seconds": total_audio,
        "configurations": [
            {
                "label": r.label,
                "device": r.device,
                "dtype": r.dtype,
                "load_seconds": r.load_seconds,
                "transcribe_seconds": r.transcribe_seconds,
                "realtime_factor": r.realtime_factor,
                "error": r.error,
                "clips": [
                    {
                        "name": c.name,
                        "seconds": c.seconds,
                        "elapsed": c.elapsed,
                        "transcript": c.transcript,
                    }
                    for c in r.clips
                ],
            }
            for r in results
        ],
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nResults: {args.output}")


if __name__ == "__main__":
    main()
