"""
Image preprocessing for receipt OCR.
Handles: noise, blur, skew/rotation, lighting/contrast issues.
"""
import cv2
import numpy as np


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def deskew(gray):
    """Estimate and correct skew angle using minAreaRect on text pixels."""
    inverted = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 20:
        return gray, 0.0

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Ignore near-zero corrections (avoid over-rotating clean scans)
    if abs(angle) < 0.3:
        return gray, 0.0

    (h, w) = gray.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated, angle


def preprocess(path, save_debug_path=None):
    """
    Full pipeline: grayscale -> denoise -> contrast normalize -> deskew -> binarize.
    Returns the processed (binarized) image ready for OCR.
    """
    img = load_image(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Denoise (handles blur/noise from real-world captures)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Normalize lighting/contrast (CLAHE handles uneven lighting better than
    # a plain histogram equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast_fixed = clahe.apply(denoised)

    # Deskew
    deskewed, angle = deskew(contrast_fixed)

    # Adaptive threshold -> clean black/white text for OCR
    binarized = cv2.adaptiveThreshold(
        deskewed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 15
    )

    if save_debug_path:
        cv2.imwrite(save_debug_path, binarized)

    return binarized, angle
