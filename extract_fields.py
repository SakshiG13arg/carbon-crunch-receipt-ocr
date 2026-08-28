"""
Key information extraction from OCR'd receipt lines.
Rule-based: regex for dates/currency + keyword heuristics for totals/items.
No ML model needed for this — receipts follow predictable enough patterns
that regex + keywords cover the task well within the time budget.
"""
import re

DATE_PATTERNS = [
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
    r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
    r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})\b",
]

# Require a plausible money shape at line end: multiple digits, or a decimal
# point present. Avoids grabbing a single stray digit (e.g. off a date line).
PRICE_AT_END = re.compile(r"([$₹€£]?\s?\d{1,3}(?:[,.]\d{3})*\.\d{2}|[$₹€£]?\s?\d{2,}(?:,\d{3})*)\s*$")
MONEY_TOKEN = re.compile(r"[$₹€£]?\s?\d{1,3}(?:[,.]\d{3})*(?:\.\d{1,2})?")

TOTAL_KEYWORDS = ["grand total", "total amount", "total due", "amount due", "total", "net amount", "balance due"]
SUBTOTAL_KEYWORDS = ["subtotal", "sub-total", "sub total"]
EXCLUDE_ITEM_KEYWORDS = [
    "total", "subtotal", "sub-total", "tax", "vat", "gst", "cash", "change",
    "balance", "amount due", "card", "visa", "mastercard", "thank you",
    "tender", "cashier", "receipt", "invoice no", "phone", "www.", "http",
]


def _clean_money(token):
    if not token:
        return None
    t = re.sub(r"[^\d.,]", "", token).replace(",", "")
    try:
        return round(float(t), 2)
    except ValueError:
        return None


def extract_date(lines):
    for line in lines:
        for pattern in DATE_PATTERNS:
            m = re.search(pattern, line["text"], re.IGNORECASE)
            if m:
                return m.group(1), line["confidence"], True  # matched pattern
    return None, 0.0, False


def extract_total(lines):
    """Prefer explicit 'total' keyword lines; fall back to the largest money value."""
    best = None
    for line in lines:
        low = line["text"].lower()
        if any(k in low for k in SUBTOTAL_KEYWORDS):
            continue  # subtotal isn't the final total
        if any(k in low for k in TOTAL_KEYWORDS):
            m = PRICE_AT_END.search(line["text"]) or MONEY_TOKEN.search(line["text"])
            if m:
                val = _clean_money(m.group(0))
                if val is not None:
                    return val, line["confidence"], True

    # Fallback: largest money value on the receipt (common heuristic — total
    # is usually the largest number)
    candidates = []
    for line in lines:
        for m in MONEY_TOKEN.finditer(line["text"]):
            val = _clean_money(m.group(0))
            if val is not None:
                candidates.append((val, line["confidence"]))
    if candidates:
        val, conf = max(candidates, key=lambda x: x[0])
        return val, conf * 0.6, False  # lower confidence: heuristic fallback, no keyword match
    return None, 0.0, False


def extract_store_name(lines):
    """Heuristic: store name is usually one of the first few non-numeric lines."""
    for line in lines[:5]:
        text = line["text"].strip()
        if len(text) < 3:
            continue
        letters = sum(c.isalpha() for c in text)
        if letters / max(len(text), 1) > 0.5 and not MONEY_TOKEN.fullmatch(text):
            return text, line["confidence"], True
    if lines:
        return lines[0]["text"], lines[0]["confidence"] * 0.5, False
    return None, 0.0, False


def extract_items(lines):
    """Lines with a trailing price and no total/tax/etc. keyword -> item + price."""
    items = []
    for line in lines:
        low = line["text"].lower()
        if any(k in low for k in EXCLUDE_ITEM_KEYWORDS):
            continue
        # A line that's itself a date (e.g. "Date: 12/08/2026") isn't an item
        if any(re.search(p, line["text"], re.IGNORECASE) for p in DATE_PATTERNS):
            continue
        m = PRICE_AT_END.search(line["text"])
        if not m:
            continue
        price = _clean_money(m.group(1))
        if price is None:
            continue
        name = line["text"][: m.start()].strip(" -:.")
        if len(name) < 2:
            continue
        items.append({
            "name": name,
            "price": price,
            "confidence": round(line["confidence"], 3),
        })
    return items
