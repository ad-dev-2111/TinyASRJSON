#!/usr/bin/env python3
"""Verify an exported TinyASR .tzf.gz artifact against LLD 02 export gates.

Checks:
1. File exists and compressed size is strictly below --max-bytes (default: 38 MB = 39,845,888 B).
2. Valid gzip magic header (1f 8b) and clean full stream decompression / CRC check.
3. Decompressed payload starts with a supported TZF magic (TZF3..TZF7).
4. Optional --cli-bin smoke test invoking dkaraush/tinyasr on --sample-wav files and
   asserting exit code 0 and zero '<unk>' tokens in output.
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import zlib
from pathlib import Path
from typing import Any

MAX_TZF_GZ_BYTES = 38 * 1024 * 1024  # 39,845,888 bytes (strictly < 38 MB)
VALID_TZF_MAGICS = (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7")


def verify_tzf_export(
    tzf_gz_path: Path,
    max_bytes: int = MAX_TZF_GZ_BYTES,
    cli_bin: Path | None = None,
    sample_wavs: list[Path] | None = None,
) -> dict[str, Any]:
    """Validate .tzf.gz archive integrity, size gate, magic header, and optional CLI smoke test."""
    errors: list[str] = []
    report: dict[str, Any] = {
        "path": str(tzf_gz_path),
        "max_bytes": max_bytes,
        "valid": False,
        "errors": errors,
    }

    if not tzf_gz_path.is_file():
        errors.append(f"File does not exist: {tzf_gz_path}")
        return report

    size_bytes = tzf_gz_path.stat().st_size
    report["size_bytes"] = size_bytes
    report["size_mb"] = round(size_bytes / (1024 * 1024), 4)
    if size_bytes >= max_bytes:
        errors.append(
            f"Size gate failed: {size_bytes} bytes ({report['size_mb']:.2f} MiB) >= limit {max_bytes} bytes"
        )

    with tzf_gz_path.open("rb") as raw_f:
        gz_magic = raw_f.read(2)
    report["gzip_header_ok"] = gz_magic == b"\x1f\x8b"
    if not report["gzip_header_ok"]:
        errors.append(f"Invalid gzip magic header: {gz_magic!r}")
        return report

    try:
        tzf_magic = b""
        decompressed_bytes = 0
        with gzip.open(tzf_gz_path, "rb") as gf:
            first = gf.read(4)
            tzf_magic = first
            decompressed_bytes += len(first)
            while True:
                chunk = gf.read(1024 * 1024)
                if not chunk:
                    break
                decompressed_bytes += len(chunk)
        report["gzip_integrity_ok"] = True
        report["decompressed_bytes"] = decompressed_bytes
        report["tzf_magic"] = tzf_magic.decode("ascii", errors="replace")
        if tzf_magic not in VALID_TZF_MAGICS:
            errors.append(
                f"Invalid TZF magic inside archive: {tzf_magic!r} (expected one of {VALID_TZF_MAGICS})"
            )
    except (OSError, EOFError, zlib.error) as exc:
        report["gzip_integrity_ok"] = False
        errors.append(f"Corrupt gzip stream: {exc}")

    if cli_bin is not None:
        cli_results: list[dict[str, Any]] = []
        if not cli_bin.is_file():
            errors.append(f"CLI binary not found: {cli_bin}")
        else:
            for wav in sample_wavs or []:
                if not wav.is_file():
                    errors.append(f"Sample WAV not found: {wav}")
                    continue
                proc = subprocess.run(
                    [str(cli_bin), str(tzf_gz_path), str(wav)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                combined = f"{proc.stdout}\n{proc.stderr}"
                has_unk = "<unk>" in combined
                cli_results.append(
                    {
                        "wav": str(wav),
                        "returncode": proc.returncode,
                        "has_unk": has_unk,
                        "stdout": proc.stdout.strip()[:500],
                    }
                )
                if proc.returncode != 0:
                    errors.append(f"CLI exited {proc.returncode} on {wav}: {proc.stderr.strip()[:200]}")
                if has_unk:
                    errors.append(f"CLI output contained '<unk>' on {wav}")
        report["cli_smoke"] = cli_results

    report["valid"] = len(errors) == 0
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tzf_gz", type=Path, help="Path to exported .tzf.gz model")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=MAX_TZF_GZ_BYTES,
        help=f"Strict upper bound on compressed size in bytes (default: {MAX_TZF_GZ_BYTES})",
    )
    parser.add_argument("--cli-bin", type=Path, default=None, help="Optional dkaraush/tinyasr CLI binary")
    parser.add_argument(
        "--sample-wav",
        action="append",
        dest="sample_wavs",
        type=Path,
        default=None,
        help="Sample 16kHz mono WAV for optional CLI smoke test (repeatable)",
    )
    args = parser.parse_args(argv)

    report = verify_tzf_export(
        tzf_gz_path=args.tzf_gz,
        max_bytes=args.max_bytes,
        cli_bin=args.cli_bin,
        sample_wavs=args.sample_wavs,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
