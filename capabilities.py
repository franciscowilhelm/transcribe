"""Which optional backends this environment can actually run.

The platform defaults should follow what is installed, not the operating
system. A Windows or Linux machine with a transformers release that carries
``cohere_asr_v2`` can run Cohere 2.0 just as well as the Mac, and Nemotron is
available wherever either MLX or ``nemotron3_diarization`` exists.

This module deliberately avoids importing torch or transformers: the
``interview.py`` wizard uses it before it decides which commands to print, and
importing those libraries there would cost seconds. Version checks are only a
defaulting hint; the real import still raises a clear error at use.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re

# First release carrying each model. Both are in transformers main before these
# releases, so a development build also passes the check.
COHERE_ASR_V2_MIN = (5, 27)
NEMOTRON3_DIARIZATION_MIN = (5, 23)


def _version_tuple(text: str) -> tuple[int, int] | None:
    match = re.match(r"\s*(\d+)\.(\d+)", text)
    return (int(match.group(1)), int(match.group(2))) if match else None


def distribution_version(name: str) -> str | None:
    """Installed version of ``name``, or None when it is not installed."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def version_at_least(name: str, minimum: tuple[int, int]) -> bool:
    version = distribution_version(name)
    parsed = _version_tuple(version) if version else None
    return parsed is not None and parsed >= minimum


def has_cohere_asr_v2() -> bool:
    """Transformers can load Cohere Transcribe 2.0 (``-e cohere2``)."""
    return version_at_least("transformers", COHERE_ASR_V2_MIN)


def has_nemotron3_diarization() -> bool:
    """Transformers can load NVIDIA Nemotron 3 Diarization."""
    return version_at_least("transformers", NEMOTRON3_DIARIZATION_MIN)


def mlx_audio_available() -> bool:
    """MLX Audio is importable (Apple Silicon)."""
    return importlib.util.find_spec("mlx_audio") is not None


def has_torchaudio() -> bool:
    """torchaudio is installed; Cohere 2.0's word aligner needs it."""
    return importlib.util.find_spec("torchaudio") is not None


def can_run_cohere2() -> bool:
    """Transformers and torchaudio together can run ``-e cohere2``."""
    return has_cohere_asr_v2() and has_torchaudio()
