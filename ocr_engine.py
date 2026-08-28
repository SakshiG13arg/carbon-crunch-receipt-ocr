"""
OCR engine: runs Tesseract, returns text lines reconstructed from
word-level output along with per-word and per-line confidence.
"""
import pytesseract
from pytesseract import Output


def run_ocr(image):
    """
    Returns:
        lines: list of dicts {text, confidence (0-1), words: [(word, conf)]}
        full_text: newline-joined text
    """
    data = pytesseract.image_to_data(image, output_type=Output.DICT, config="--psm 6")

    n = len(data["text"])
    line_map = {}
    for i in range(n):
        word = data["text"][i].strip()
        conf = float(data["conf"][i])
        if not word or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        line_map.setdefault(key, []).append((word, conf))

    lines = []
    for key in sorted(line_map.keys()):
        words = line_map[key]
        text = " ".join(w for w, _ in words)
        avg_conf = sum(c for _, c in words) / len(words) / 100.0  # normalize to 0-1
        lines.append({"text": text, "confidence": round(avg_conf, 3), "words": words})

    full_text = "\n".join(l["text"] for l in lines)
    return lines, full_text
