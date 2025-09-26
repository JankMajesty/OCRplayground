"""Pixtral OCR pipeline for historical newspaper images."""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
from pathlib import Path
from typing import Iterable, List

import requests
from PIL import Image, ImageOps
from tqdm import tqdm
from dotenv import load_dotenv


DEFAULT_PROMPT = (
    "You are assisting with high-fidelity OCR of 1860s Mississippi newspaper pages. "
    "Transcribe the page faithfully, preserving the original spelling, punctuation, "
    "and capitalization. Represent separate columns using blank lines and retain "
    "the natural reading order from top-left to bottom-right."
)


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Pixtral OCR over a folder of images.")
    parser.add_argument(
        "input_dir",
        type=Path,
        nargs="?",
        default=Path("data/VDT"),
        help="Directory containing page images to transcribe.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/pixtral"),
        help="Directory to write per-page transcription files.",
    )
    parser.add_argument(
        "--model",
        default="pixtral-12b-2409",
        help="Pixtral model identifier to use.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Mistral API key (falls back to MISTRAL_API_KEY environment variable).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Custom system prompt for the transcription task.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature to pass to the model (0 for deterministic).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=4096,
        help="Cap on tokens the model may emit (0 leaves the API default).",
    )
    parser.add_argument(
        "--long-edge",
        type=int,
        default=2600,
        help="Resize images so the longest edge matches this many pixels (0 disables).",
    )
    parser.add_argument(
        "--contrast",
        action="store_true",
        help="Apply autocontrast before encoding (can help on faint scans).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip images that already have an output file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the pages that would be processed without calling the API.",
    )
    return parser.parse_args(argv)


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def gather_images(input_dir: Path) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    image_paths = sorted(
        p for p in input_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No supported image files found in {input_dir}")
    return image_paths


def encode_image(path: Path, long_edge: int, use_contrast: bool) -> str:
    with Image.open(path) as img:
        img = img.convert("RGB")
        if long_edge and max(img.size) > long_edge:
            scale = long_edge / max(img.size)
            new_size = (int(img.width * scale), int(img.height * scale))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        if use_contrast:
            img = ImageOps.autocontrast(img)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=90, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def build_messages(prompt: str, encoded_image: str) -> Iterable[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": encoded_image},
                },
            ],
        }
    ]


def extract_text(choice_content) -> str:
    if isinstance(choice_content, str):
        return choice_content.strip()
    if isinstance(choice_content, dict):
        text = choice_content.get("text")
        if text:
            return text.strip()
        nested = choice_content.get("content")
        if nested:
            return extract_text(nested)
    parts = []
    for block in choice_content:
        if isinstance(block, str):
            parts.append(block)
            continue
        text = block.get("text") if isinstance(block, dict) else None
        if text:
            parts.append(text)
    return "\n".join(part.strip() for part in parts if part.strip())


def transcribe_image(
    api_key: str,
    image_path: Path,
    prompt: str,
    model: str,
    long_edge: int,
    use_contrast: bool,
    temperature: float,
    max_output_tokens: int,
) -> str:
    encoded = encode_image(image_path, long_edge=long_edge, use_contrast=use_contrast)
    messages = build_messages(prompt=prompt, encoded_image=encoded)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if max_output_tokens:
        payload["max_output_tokens"] = max_output_tokens
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = requests.post(
        "https://api.mistral.ai/v1/chat/completions",
        json=payload,
        headers=headers,
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    return extract_text(choice["message"]["content"])


def main(argv: List[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    load_dotenv()
    api_key = args.api_key or os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        print("Error: Provide an API key via --api-key or MISTRAL_API_KEY.", file=sys.stderr)
        return 1

    if args.dry_run:
        images = gather_images(args.input_dir)
        for img in images:
            print(img)
        return 0

    ensure_output_dir(args.output_dir)
    images = gather_images(args.input_dir)

    progress = tqdm(images, desc="Transcribing", unit="page")
    for image_path in progress:
        output_path = args.output_dir / (image_path.stem + ".txt")
        if args.skip_existing and output_path.exists():
            continue

        try:
            text = transcribe_image(
                api_key=api_key,
                image_path=image_path,
                prompt=args.prompt,
                model=args.model,
                long_edge=args.long_edge,
                use_contrast=args.contrast,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
            )
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            detail = exc.response.text if exc.response is not None else ""
            progress.write(f"[ERROR] {image_path.name}: HTTP {status} - {detail or exc}")
            continue
        except Exception as exc:  # noqa: BLE001
            progress.write(f"[ERROR] {image_path.name}: {exc}")
            continue

        output_path.write_text(text, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
