# Receipt OCR & Expense Summary Pipeline

Extracts structured, confidence-scored data (store name, date, items, total)
from receipt images and rolls it up into an expense summary.

## Setup

```bash
sudo apt-get install tesseract-ocr      # OCR engine binary
pip install -r requirements.txt
```

## Run

```bash
python main.py --input ./receipts --output ./outputs
```

- `--input`: folder of receipt images (jpg/png/etc.)
- `--output`: where per-receipt JSON + `summary.json` are written (default `./outputs`)

Each receipt produces `outputs/<filename>.json`:

```json
{
  "store_name": {"value": "...", "confidence": 0.93, "low_confidence": false},
  "date": {"value": "...", "confidence": 0.88, "low_confidence": false},
  "items": [{"name": "...", "price": 12.5, "confidence": 0.9}],
  "total_amount": {"value": 45.0, "confidence": 0.96, "low_confidence": false},
  "status": "ok",
  "error": null
}
```

`outputs/summary.json` aggregates total spend, transaction count, and
spend per store across every receipt processed.

## Approach

1. **Preprocessing** (`preprocessing.py`) — grayscale, denoise
   (`fastNlMeansDenoising`), CLAHE contrast correction for uneven lighting,
   auto-deskew (`minAreaRect` on text pixels), adaptive thresholding to
   binarize for OCR.
2. **OCR** (`ocr_engine.py`) — Tesseract via `pytesseract`, using
   word-level output (`image_to_data`) so every word carries a confidence
   score; words are regrouped into lines for field parsing.
3. **Field extraction** (`extract_fields.py`) — rule-based, not ML:
   - *Date*: regex over common date formats.
   - *Total*: keyword search ("total", "amount due", etc., explicitly
     excluding "subtotal"); falls back to the largest money value on the
     receipt if no keyword line is found.
   - *Store name*: first short, mostly-alphabetic line near the top.
   - *Items*: lines with a money value at the end, excluding lines that
     match total/tax/date/payment keywords.
4. **Confidence scoring** (`confidence.py`) — blends OCR word confidence
   with a bonus/penalty for whether the value came from a validated
   pattern match vs. a loose fallback guess. Anything under 0.7, or a
   field that came back `null`, is flagged `low_confidence: true`.
5. **Financial summary** — aggregated in `main.py` from all per-receipt
   totals: total spend, transaction count, spend per store.
6. **Edge cases** — every receipt is processed inside a try/except so one
   corrupt/unreadable/blank image never kills the batch; it just produces
   a record with `status: "error"` (or `"no_text_detected"`) and null
   fields instead of crashing.

## Tools used

Tesseract OCR (via `pytesseract`), OpenCV for preprocessing, plain
regex/keyword heuristics for field extraction — no external ML model
training required, which keeps the pipeline fast to run and easy to
reason about.

## Challenges

- Tesseract's confidence and accuracy are sensitive to image quality;
  low-light/blurry receipts genuinely need the preprocessing step, and
  even then some digits get misread (e.g. `0`↔`6`, `1`↔`l`) — this is
  reflected honestly in the confidence scores rather than hidden.
- Distinguishing "total" from "subtotal" and payment-method lines needed
  an explicit exclude-list; a naive "contains total" match kept false-
  positiving.
- Item-line parsing is the least reliable field: multi-column layouts
  (name ... qty ... unit price ... line total) aren't handled, only
  "description ... single trailing price".

## Possible improvements (if more time)

- Layout-aware extraction (e.g. bounding-box positions) instead of
  line-text regex, to handle multi-column item tables.
- Swap/augment Tesseract with EasyOCR or a fine-tuned model for noisier
  real-world images — the module boundary (`ocr_engine.py`) is built so
  the OCR engine can be swapped without touching field extraction.
- Learned field-confidence calibration instead of the fixed heuristic
  weight, once enough labeled receipts exist to validate against.
