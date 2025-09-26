"""Convenience wrapper to run Pixtral OCR on the VDT test set."""

from __future__ import annotations

import sys
from typing import List

from pixtral_ocr import main as pixtral_main


DEFAULT_ARGV: List[str] = [
    "data/VDTtest",
    "--output-dir",
    "outputs/pixtral_test",
]


def main(argv: List[str] | None = None) -> int:
    args = DEFAULT_ARGV.copy()
    if argv is None:
        args.extend(sys.argv[1:])
    else:
        args.extend(argv)
    return pixtral_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
