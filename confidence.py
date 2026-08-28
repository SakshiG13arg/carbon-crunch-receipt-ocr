"""
Field-level confidence = OCR confidence blended with a heuristic bonus/penalty
for whether the value passed pattern validation (regex/keyword match) or was
only a fallback guess.
"""

LOW_CONFIDENCE_THRESHOLD = 0.7


def score_field(ocr_conf, pattern_matched, weight_pattern=0.3):
    """
    ocr_conf: 0-1 average OCR confidence for the text the field came from
    pattern_matched: bool, True if a validated pattern/keyword was found
                      (not just a loose fallback heuristic)
    """
    ocr_conf = max(0.0, min(1.0, ocr_conf))
    bonus = weight_pattern if pattern_matched else -weight_pattern
    score = ocr_conf * (1 - weight_pattern) + weight_pattern * (1.0 if pattern_matched else 0.0)
    return round(max(0.0, min(1.0, score)), 3)


def build_field(value, ocr_conf, pattern_matched):
    conf = score_field(ocr_conf, pattern_matched)
    return {
        "value": value,
        "confidence": conf,
        "low_confidence": conf < LOW_CONFIDENCE_THRESHOLD or value is None,
    }
