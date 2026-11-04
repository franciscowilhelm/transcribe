"""Make the scripts' progress lines printable on a Windows console.

Progress lines use ✓, ✗, ⚠ and →, which a cp1252 console cannot encode: the
line raises UnicodeEncodeError *after* the work is done, so the output file is
written and the run then dies. Reconfiguring the streams to UTF-8 at entry
takes a UTF-8-capable terminal, and replaces what it cannot encode instead of
crashing.
"""

from __future__ import annotations

import sys


def force_utf8() -> None:
    """Print progress lines on any console without an encoding crash."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
