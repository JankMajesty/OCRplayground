## Pixtral OCR Playground

Run Pixtral 12B OCR on the historical newspaper scans in `data/VDT`.

### Requirements
- Python 3.12+
- Mistral API access with the `pixtral-12b-2409` model enabled
- Optional: a `.env` file for local secrets management

### Setup
1. Create and activate a virtualenv.
2. Install dependencies: `pip install -e .`
3. Provide your API key:
   - Either export `MISTRAL_API_KEY` in the shell, or
   - Create a `.env` file alongside this README with `MISTRAL_API_KEY=...`

### Run OCR
```
python pixtral_ocr.py \
  data/VDT \
  --output-dir outputs/pixtral \
  --model pixtral-12b-2409 \
  --skip-existing
```

Each image becomes a `.txt` file in `outputs/pixtral`. Use `--dry-run` to preview the pages and `--contrast` if pages are faint.

### Quick test set
For smoke tests against a smaller folder (`data/VDTtest`), run the wrapper script. Outputs are written to `outputs/pixtral_test`.
```
python pixtral_ocr_test.py --dry-run
python pixtral_ocr_test.py --skip-existing
```

### Prompt tuning
The default prompt is tuned for 1860s Mississippi newspapers. Adjust `--prompt` if you need modernized spelling, structured JSON, or metadata extraction in addition to raw text.

### Troubleshooting
- Large scans: lower `--long-edge` to keep the encoded image under API limits (try 2000).
- Retention of faded text: combine `--contrast` with manual pre-processing (e.g., ImageMagick) before sending to the API.
- Rate limits: re-run with `--skip-existing` so failed pages can be retried without duplication.
