"""
ai/image_similarity.py — Computer Vision Similarity & Visual Feature Extraction.

Primary Model: CLIP (via sentence-transformers 'clip-ViT-B-32' when installed & cached/available)
Fallback Model: OpenCV Multi-Feature Vision Engine (HSV Color Histogram + ORB Keypoints + Edge/Aspect)

Never uses random numbers or fake scores. Clearly reports which engine produced each score.
"""

import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

# Lazy singleton state for optional CLIP model
_CLIP_MODEL = None
_CLIP_CHECKED = False
_CLIP_AVAILABLE = False


def _get_clip_model():
    """Attempt to load CLIP once; gracefully fall back to OpenCV if unavailable."""
    global _CLIP_MODEL, _CLIP_CHECKED, _CLIP_AVAILABLE
    if _CLIP_CHECKED:
        return _CLIP_MODEL

    _CLIP_CHECKED = True
    try:
        from sentence_transformers import SentenceTransformer

        # Load locally if cached or available; do not crash if offline
        _CLIP_MODEL = SentenceTransformer("clip-ViT-B-32")
        _CLIP_AVAILABLE = True
    except Exception:
        _CLIP_MODEL = None
        _CLIP_AVAILABLE = False
    return _CLIP_MODEL


def get_vision_engine_status() -> Dict[str, Any]:
    """Return human-readable status of the active computer vision backend."""
    # Check whether sentence_transformers is importable without forcing a blocking download on homepage
    if _CLIP_CHECKED:
        if _CLIP_AVAILABLE:
            return {"name": "CLIP (ViT-B-32)", "is_fallback": False}
        return {"name": "OpenCV (HSV+ORB)", "is_fallback": True}

    try:
        import sentence_transformers  # noqa: F401
        return {"name": "CLIP / OpenCV Ready", "is_fallback": False}
    except ImportError:
        return {"name": "OpenCV (HSV+ORB)", "is_fallback": True}


def _rgb_to_hex(rgb: List[int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


def analyze_image_features(image_abs_path: str) -> Dict[str, Any]:
    """
    Extract deterministic visual descriptors from an image using OpenCV:
    - Width, height, aspect ratio
    - Top 3 dominant colors (hex) via quantized RGB clustering
    - Edge density (Canny edge ratio)
    - Brightness level
    """
    if not image_abs_path or not os.path.isfile(image_abs_path):
        return {
            "has_image": False,
            "summary": "No image uploaded for this report.",
            "dominant_colors": [],
        }

    img_bgr = cv2.imread(image_abs_path)
    if img_bgr is None:
        return {
            "has_image": False,
            "summary": "Uploaded file could not be decoded as a valid image.",
            "dominant_colors": [],
        }

    height, width = img_bgr.shape[:2]
    aspect_ratio = round(width / max(height, 1), 2)

    # Resize to fast working thumbnail for color & edge analysis
    thumb = cv2.resize(img_bgr, (160, 160), interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
    pixels = img_rgb.reshape((-1, 3)).astype(np.float32)

    # K-means (k=3) for deterministic dominant color palette
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    cv2.setRNGSeed(42)
    _, labels, centers = cv2.kmeans(
        pixels, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    counts = np.bincount(labels.flatten())
    sorted_idx = np.argsort(-counts)
    dominant_colors = [_rgb_to_hex(centers[idx].tolist()) for idx in sorted_idx]

    # Canny edge density & brightness
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = round(float(np.mean(edges > 0)) * 100.0, 1)
    brightness = round(float(np.mean(gray)) / 255.0 * 100.0, 1)

    lighting_desc = "bright" if brightness > 62 else ("balanced" if brightness > 35 else "dark-toned")
    detail_desc = "high visual detail" if edge_density > 12 else "clean/smooth surface"

    summary = (
        f"Resolution {width}x{height}px (aspect {aspect_ratio}), "
        f"{lighting_desc} exposure ({brightness}% luminance) with {detail_desc} ({edge_density}% edge density)."
    )

    return {
        "has_image": True,
        "width": int(width),
        "height": int(height),
        "aspect_ratio": aspect_ratio,
        "dominant_colors": dominant_colors,
        "edge_density": edge_density,
        "brightness": brightness,
        "summary": summary,
    }


def _opencv_similarity(path1: str, path2: str) -> Dict[str, Any]:
    """
    Compute deterministic visual similarity (0..100) using OpenCV:
    1. HSV 3D Color Histogram Correlation (50%)
    2. ORB Keypoint Descriptor Matching (30%)
    3. Grayscale Structural Histogram + Aspect Ratio Similarity (20%)
    """
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)
    if img1 is None or img2 is None:
        return {
            "score": 0.0,
            "engine": "OpenCV Vision Fallback (HSV+ORB)",
            "details": "One or both image files could not be read.",
        }

    # Normalize resolution for fair histogram & feature comparison
    size = (256, 256)
    r1 = cv2.resize(img1, size, interpolation=cv2.INTER_AREA)
    r2 = cv2.resize(img2, size, interpolation=cv2.INTER_AREA)

    # 1. HSV Color Histogram Comparison
    hsv1 = cv2.cvtColor(r1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(r2, cv2.COLOR_BGR2HSV)
    hist1 = cv2.calcHist([hsv1], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    hist2 = cv2.calcHist([hsv2], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)
    hsv_corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    hsv_score = max(0.0, min(1.0, (hsv_corr + 1.0) / 2.0)) * 100.0

    # 2. ORB Keypoint Feature Matching
    gray1 = cv2.cvtColor(r1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(r2, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=400)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    orb_score = 0.0
    good_matches_count = 0
    if des1 is not None and des2 is not None and len(kp1) >= 4 and len(kp2) >= 4:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn_matches = bf.knnMatch(des1, des2, k=2)
        good_matches = []
        for pair in knn_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.78 * n.distance:
                    good_matches.append(m)
        good_matches_count = len(good_matches)
        denom = max(1, min(len(kp1), len(kp2)) * 0.35)
        orb_score = min(1.0, good_matches_count / denom) * 100.0

    # 3. Structural Edge/Luminance & Aspect Similarity
    g_hist1 = cv2.calcHist([gray1], [0], None, [32], [0, 256])
    g_hist2 = cv2.calcHist([gray2], [0], None, [32], [0, 256])
    cv2.normalize(g_hist1, g_hist1)
    cv2.normalize(g_hist2, g_hist2)
    gray_corr = cv2.compareHist(g_hist1, g_hist2, cv2.HISTCMP_CORREL)
    gray_score = max(0.0, min(1.0, (gray_corr + 1.0) / 2.0)) * 100.0

    ar1 = img1.shape[1] / max(img1.shape[0], 1)
    ar2 = img2.shape[1] / max(img2.shape[0], 1)
    ar_score = (min(ar1, ar2) / max(ar1, ar2)) * 100.0
    struct_score = 0.7 * gray_score + 0.3 * ar_score

    combined = round(0.50 * hsv_score + 0.30 * orb_score + 0.20 * struct_score, 2)
    details = (
        f"OpenCV Vision Fallback: HSV color correlation {hsv_score:.1f}%, "
        f"ORB keypoint match {orb_score:.1f}% ({good_matches_count} matched keypoints), "
        f"structural/aspect similarity {struct_score:.1f}%."
    )
    return {
        "score": combined,
        "engine": "OpenCV Vision Fallback (HSV+ORB)",
        "details": details,
    }


def compute_image_similarity(
    image_path_1: Optional[str],
    image_path_2: Optional[str],
) -> Dict[str, Any]:
    """
    Compare two images and return a 0-100 similarity score plus explanation.
    Uses CLIP embeddings blended with OpenCV color validation when available,
    or falls back seamlessly to OpenCV HSV + ORB + Structural analysis.
    """
    if not image_path_1 or not image_path_2:
        return {
            "score": 0.0,
            "engine": "None (Missing Image)",
            "details": "Image comparison skipped because one or both reports do not have an uploaded photo.",
        }

    if not os.path.isfile(image_path_1) or not os.path.isfile(image_path_2):
        return {
            "score": 0.0,
            "engine": "None (File Not Found)",
            "details": "One or both image files could not be located on disk.",
        }

    # Always compute OpenCV color/structural analysis for reliable color sensitivity & fallback
    cv_result = _opencv_similarity(image_path_1, image_path_2)

    clip_model = _get_clip_model()
    if clip_model is not None:
        try:
            pil1 = Image.open(image_path_1).convert("RGB")
            pil2 = Image.open(image_path_2).convert("RGB")
            emb = clip_model.encode([pil1, pil2], normalize_embeddings=True)
            cos_sim = float(np.dot(emb[0], emb[1]))
            # CLIP image cosine similarity typically sits in [0.45, 0.98] for natural photos
            clip_score = max(0.0, min(100.0, ((cos_sim - 0.35) / 0.65) * 100.0))
            # Blend 75% CLIP semantic vision + 25% OpenCV color/ORB score
            final_score = round(0.75 * clip_score + 0.25 * cv_result["score"], 2)
            return {
                "score": final_score,
                "engine": "CLIP (ViT-B-32) + OpenCV",
                "details": (
                    f"CLIP semantic vision similarity {clip_score:.1f}% blended with "
                    f"OpenCV color/ORB verification ({cv_result['score']:.1f}%)."
                ),
            }
        except Exception:
            pass

    return cv_result

