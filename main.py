"""
Run the full receipt OCR pipeline over a folder of images.

Usage:
    python main.py --input ./receipts --output ./outputs
"""
import argparse
import json
import os
import sys
import traceback
import pytesseract
from collections import defaultdict

from preprocessing import preprocess
from ocr_engine import run_ocr
from extract_fields import extract_date, extract_total, extract_store_name, extract_items
from confidence import build_field

# Windows only: point pytesseract at the installed Tesseract executable.
# (Not needed on Mac/Linux, where it's found on PATH automatically.)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp")


def process_receipt(path):
    """Returns a structured, confidence-scored dict for one receipt. Never raises —
    edge cases (unreadable/blank/corrupt images) degrade to null fields instead
    of crashing the batch."""
    result = {
        "file": os.path.basename(path),
        "store_name": build_field(None, 0.0, False),
        "date": build_field(None, 0.0, False),
        "items": [],
        "total_amount": build_field(None, 0.0, False),
        "status": "ok",
        "error": None,
    }
    try:
        processed_img, _ = preprocess(path)
        lines, full_text = run_ocr(processed_img)

        if not lines:
            result["status"] = "no_text_detected"
            return result

        name, name_conf, name_matched = extract_store_name(lines)
        date, date_conf, date_matched = extract_date(lines)
        total, total_conf, total_matched = extract_total(lines)
        items = extract_items(lines)

        result["store_name"] = build_field(name, name_conf, name_matched)
        result["date"] = build_field(date, date_conf, date_matched)
        result["total_amount"] = build_field(total, total_conf, total_matched)
        result["items"] = items

        if total is None:
            result["status"] = "partial_extraction"

    except Exception as e:  # noqa: BLE001 - want to record and continue, not crash the batch
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"

    return result


def build_summary(receipts):
    total_spend = 0.0
    per_store = defaultdict(float)
    counted = 0
    for r in receipts:
        amt = r["total_amount"]["value"]
        store = r["store_name"]["value"] or "Unknown"
        if amt is not None:
            total_spend += amt
            per_store[store] += amt
            counted += 1
    return {
        "total_spend": round(total_spend, 2),
        "number_of_transactions": counted,
        "receipts_processed": len(receipts),
        "spend_per_store": {k: round(v, 2) for k, v in per_store.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Folder of receipt images")
    ap.add_argument("--output", default="./outputs", help="Folder to write JSON results")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    files = [f for f in sorted(os.listdir(args.input)) if f.lower().endswith(IMG_EXTS)]

    if not files:
        print(f"No images found in {args.input}", file=sys.stderr)
        sys.exit(1)

    receipts = []
    for f in files:
        path = os.path.join(args.input, f)
        print(f"Processing {f} ...")
        try:
            r = process_receipt(path)
        except Exception:
            traceback.print_exc()
            r = {"file": f, "status": "fatal_error"}
        receipts.append(r)

        out_path = os.path.join(args.output, os.path.splitext(f)[0] + ".json")
        with open(out_path, "w") as fh:
            json.dump(r, fh, indent=2)

        low_conf_fields = [
            k for k in ("store_name", "date", "total_amount")
            if isinstance(r.get(k), dict) and r[k].get("low_confidence")
        ]
        if low_conf_fields:
            print(f"  ! low confidence: {low_conf_fields}")

    summary = build_summary(receipts)
    with open(os.path.join(args.output, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\nDone.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
