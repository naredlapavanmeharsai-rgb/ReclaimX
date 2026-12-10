"""
ai/image_similarity.py — Computer Vision Similarity & Visual Feature Extraction.

Tier 1 (Optional Heavy ML): CLIP ('clip-ViT-B-32') via sentence-transformers
Tier 2 (Local CV): OpenCV Multi-Feature Vision Engine (HSV Histogram + ORB Keypoints + Edge/Aspect)
Tier 3 (Serverless <10 MB Pure-Python): Pure-Python PNG Pixel Decoder + Color Histogram & Spatial Grid
       + Binary Header Dimension & Structural Signature Analyzer (zero C-extension dependencies).

Never uses random numbers or fake scores. Clearly reports which engine produced each score.
"""

import math
import os
import struct
import zlib
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2
    import numpy as np
    _OPENCV_AVAILABLE = True
except ImportError:
    cv2 = None  # type: ignore
    np = None  # type: ignore
    _OPENCV_AVAILABLE = False

try:
    from PIL import Image
    _PIL_AVAILABLE = True
except ImportError:
    Image = None  # type: ignore
    _PIL_AVAILABLE = False

# Lazy singleton state for optional CLIP model
_CLIP_MODEL = None
_CLIP_CHECKED = False
_CLIP_AVAILABLE = False


def _get_clip_model():
    """Attempt to load CLIP once; gracefully fall back if unavailable."""
    global _CLIP_MODEL, _CLIP_CHECKED, _CLIP_AVAILABLE
    if _CLIP_CHECKED:
        return _CLIP_MODEL

    _CLIP_CHECKED = True
    try:
        from sentence_transformers import SentenceTransformer

        _CLIP_MODEL = SentenceTransformer("clip-ViT-B-32")
        _CLIP_AVAILABLE = True
    except Exception:
        _CLIP_MODEL = None
        _CLIP_AVAILABLE = False
    return _CLIP_MODEL


def get_vision_engine_status() -> Dict[str, Any]:
    """Return human-readable status of the active computer vision backend."""
    if _CLIP_CHECKED and _CLIP_AVAILABLE:
        return {"name": "CLIP (ViT-B-32)", "is_fallback": False}

    try:
        import sentence_transformers  # noqa: F401
        return {"name": "CLIP / OpenCV Ready", "is_fallback": False}
    except ImportError:
        pass

    if _OPENCV_AVAILABLE:
        return {"name": "OpenCV (HSV+ORB)", "is_fallback": True}

    return {"name": "Pure-Python Vision (Color+Grid)", "is_fallback": True}


def _rgb_to_hex(rgb: List[int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


# ---------------------------------------------------------------------------
# Pure-Python Image Header & PNG Pixel Decoder (used in <10 MB Serverless mode)
# ---------------------------------------------------------------------------
def parse_image_dimensions_stdlib(raw: bytes) -> Optional[Tuple[int, int, str]]:
    """
    Validate and extract (width, height, format) from PNG, JPEG, GIF, or WEBP
    bytes using only Python stdlib. Returns None if invalid/unrecognized.
    """
    if len(raw) < 12:
        return None

    # PNG
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 24 and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        if w > 0 and h > 0:
            return (w, h, "PNG")
        return None

    # GIF
    if raw[:6] in (b"GIF87a", b"GIF89a") and len(raw) >= 10:
        w, h = struct.unpack("<HH", raw[6:10])
        if w > 0 and h > 0:
            return (w, h, "GIF")
        return None

    # WEBP
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP" and len(raw) >= 30:
        chunk = raw[12:16]
        if chunk == b"VP8X" and len(raw) >= 30:
            w = 1 + int.from_bytes(raw[24:27], "little")
            h = 1 + int.from_bytes(raw[27:30], "little")
            return (w, h, "WEBP")
        if chunk == b"VP8 " and len(raw) >= 30:
            w = struct.unpack("<H", raw[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", raw[28:30])[0] & 0x3FFF
            if w > 0 and h > 0:
                return (w, h, "WEBP")
        if chunk == b"VP8L" and len(raw) >= 25:
            bits = struct.unpack("<I", raw[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            return (w, h, "WEBP")
        return (1, 1, "WEBP")

    # JPEG
    if raw[:3] == b"\xff\xd8\xff":
        idx = 2
        n = len(raw)
        while idx + 4 < n:
            if raw[idx] != 0xFF:
                idx += 1
                continue
            marker = raw[idx + 1]
            idx += 2
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            if idx + 2 > n:
                break
            seg_len = struct.unpack(">H", raw[idx : idx + 2])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3) and idx + 7 <= n:
                h, w = struct.unpack(">HH", raw[idx + 3 : idx + 7])
                if w > 0 and h > 0:
                    return (w, h, "JPEG")
            if seg_len < 2:
                break
            idx += seg_len
        return (1, 1, "JPEG")

    return None


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_rgb_grid(
    raw: bytes, target_size: int = 32
) -> Optional[Tuple[int, int, List[Tuple[int, int, int]]]]:
    """
    Decode 8-bit non-interlaced PNG (RGB, RGBA, Grayscale, Gray+Alpha) using stdlib zlib
    and downsample via nearest-neighbor to a target_size x target_size RGB list.
    """
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return None

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_parts: List[bytes] = []

    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk_data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR" and len(chunk_data) >= 13:
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(
                ">IIBBBBB", chunk_data[:13]
            )
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            break

    if bit_depth != 8 or interlace != 0 or width <= 0 or height <= 0:
        return None

    bpp_map = {0: 1, 2: 3, 4: 2, 6: 4}  # Gray, RGB, Gray+A, RGBA
    if color_type not in bpp_map or not idat_parts:
        return None
    bpp = bpp_map[color_type]

    try:
        decompressed = zlib.decompress(b"".join(idat_parts))
    except Exception:
        return None

    stride = width * bpp
    expected = height * (stride + 1)
    if len(decompressed) < expected:
        return None

    # Reconstruct scanlines (PNG filters 0..4)
    recon_rows: List[bytearray] = []
    prev_row = bytearray(stride)
    offset = 0
    for _ in range(height):
        ftype = decompressed[offset]
        row = bytearray(decompressed[offset + 1 : offset + 1 + stride])
        offset += 1 + stride
        if ftype == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev_row[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        recon_rows.append(row)
        prev_row = row

    # Downsample to target_size x target_size RGB tuples
    grid: List[Tuple[int, int, int]] = []
    for ty in range(target_size):
        sy = min(height - 1, (ty * height) // target_size)
        src_row = recon_rows[sy]
        for tx in range(target_size):
            sx = min(width - 1, (tx * width) // target_size)
            idx = sx * bpp
            if bpp == 1 or bpp == 2:
                g = src_row[idx]
                grid.append((g, g, g))
            else:
                grid.append((src_row[idx], src_row[idx + 1], src_row[idx + 2]))

    return (width, height, grid)


def _cosine_vectors(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return dot / (n1 * n2)


def _pure_python_analyze(image_abs_path: str) -> Dict[str, Any]:
    """Deterministic stdlib visual analyzer used when OpenCV is unavailable."""
    with open(image_abs_path, "rb") as f:
        raw = f.read()

    meta = parse_image_dimensions_stdlib(raw)
    if not meta:
        return {
            "has_image": False,
            "summary": "Uploaded file could not be decoded as a valid image.",
            "dominant_colors": [],
        }

    width, height, fmt = meta
    aspect_ratio = round(width / max(height, 1), 2)
    decoded = _decode_png_rgb_grid(raw, target_size=32) if fmt == "PNG" else None

    if decoded is not None:
        _, _, pixels = decoded
        # Quantized 5-bit color buckets for top 3 dominant colors
        buckets: Counter = Counter()
        bucket_sums: Dict[Tuple[int, int, int], List[int]] = {}
        lums: List[float] = []
        edge_hits = 0
        side = 32
        for i, (r, g, b) in enumerate(pixels):
            key = (r >> 5, g >> 5, b >> 5)
            buckets[key] += 1
            if key not in bucket_sums:
                bucket_sums[key] = [0, 0, 0]
            bucket_sums[key][0] += r
            bucket_sums[key][1] += g
            bucket_sums[key][2] += b
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            lums.append(lum)
            if i % side < side - 1:
                nr, ng, nb = pixels[i + 1]
                nlum = 0.299 * nr + 0.587 * ng + 0.114 * nb
                if abs(lum - nlum) > 22:
                    edge_hits += 1

        dominant_colors = []
        for key, cnt in buckets.most_common(3):
            sr, sg, sb = bucket_sums[key]
            dominant_colors.append(_rgb_to_hex([sr // cnt, sg // cnt, sb // cnt]))

        brightness = round((sum(lums) / max(1, len(lums))) / 255.0 * 100.0, 1)
        edge_density = round((edge_hits / max(1, len(pixels))) * 100.0, 1)
        summary = (
            f"{fmt} {width}x{height}px (aspect {aspect_ratio}), "
            f"{brightness}% luminance with {edge_density}% edge contrast."
        )
        return {
            "has_image": True,
            "width": width,
            "height": height,
            "aspect_ratio": aspect_ratio,
            "dominant_colors": dominant_colors,
            "edge_density": edge_density,
            "brightness": brightness,
            "summary": summary,
        }

    return {
        "has_image": True,
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "dominant_colors": [],
        "summary": f"{fmt} image {width}x{height}px (aspect {aspect_ratio}).",
    }


def _pure_python_similarity(path1: str, path2: str) -> Dict[str, Any]:
    """
    Compute deterministic visual similarity (0..100) using only Python stdlib:
    - For PNG pairs: 3D quantized RGB color histogram cosine (55%) + 8x8 spatial color grid (35%) + aspect ratio (10%)
    - For JPEG/GIF/WEBP pairs: Aspect ratio + binary payload structural distribution cosine
    """
    with open(path1, "rb") as f1:
        raw1 = f1.read()
    with open(path2, "rb") as f2:
        raw2 = f2.read()

    meta1 = parse_image_dimensions_stdlib(raw1)
    meta2 = parse_image_dimensions_stdlib(raw2)
    if not meta1 or not meta2:
        return {
            "score": 0.0,
            "engine": "Pure-Python Vision (Invalid File)",
            "details": "One or both image files could not be parsed.",
        }

    w1, h1, fmt1 = meta1
    w2, h2, fmt2 = meta2
    ar1 = w1 / max(h1, 1)
    ar2 = w2 / max(h2, 1)
    ar_score = (min(ar1, ar2) / max(ar1, ar2)) * 100.0

    dec1 = _decode_png_rgb_grid(raw1, target_size=32) if fmt1 == "PNG" else None
    dec2 = _decode_png_rgb_grid(raw2, target_size=32) if fmt2 == "PNG" else None

    if dec1 is not None and dec2 is not None:
        _, _, px1 = dec1
        _, _, px2 = dec2

        # 1. 4x4x4 = 64-bin quantized RGB histogram
        hist1 = [0.0] * 64
        hist2 = [0.0] * 64
        for r, g, b in px1:
            hist1[((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6)] += 1.0
        for r, g, b in px2:
            hist2[((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6)] += 1.0
        color_score = _cosine_vectors(hist1, hist2) * 100.0

        # 2. 8x8 spatial block average RGB similarity (from 32x32 grid -> 4x4 blocks)
        block_diffs: List[float] = []
        for by in range(8):
            for bx in range(8):
                r1_s = g1_s = b1_s = r2_s = g2_s = b2_s = 0
                for dy in range(4):
                    for dx in range(4):
                        idx = (by * 4 + dy) * 32 + (bx * 4 + dx)
                        r1_s += px1[idx][0]
                        g1_s += px1[idx][1]
                        b1_s += px1[idx][2]
                        r2_s += px2[idx][0]
                        g2_s += px2[idx][1]
                        b2_s += px2[idx][2]
                dist = (
                    abs(r1_s - r2_s) + abs(g1_s - g2_s) + abs(b1_s - b2_s)
                ) / (16.0 * 3.0 * 255.0)
                block_diffs.append(1.0 - dist)
        grid_score = (sum(block_diffs) / len(block_diffs)) * 100.0

        combined = round(0.55 * color_score + 0.35 * grid_score + 0.10 * ar_score, 2)
        return {
            "score": combined,
            "engine": "Pure-Python Vision (Color+Grid)",
            "details": (
                f"Pure-Python Vision: 3D RGB histogram match {color_score:.1f}%, "
                f"8x8 spatial color grid {grid_score:.1f}%, aspect similarity {ar_score:.1f}%."
            ),
        }

    # Non-PNG fallback when OpenCV/Pillow are not installed: byte-entropy histogram + aspect
    bhist1 = [0.0] * 32
    bhist2 = [0.0] * 32
    for byte in raw1[:32768]:
        bhist1[byte >> 3] += 1.0
    for byte in raw2[:32768]:
        bhist2[byte >> 3] += 1.0
    struct_sim = _cosine_vectors(bhist1, bhist2) * 100.0
    combined = round(0.65 * struct_sim + 0.35 * ar_score, 2)
    return {
        "score": combined,
        "engine": "Pure-Python Vision (Header+Signature)",
        "details": (
            f"Pure-Python binary header match ({fmt1} {w1}x{h1} vs {fmt2} {w2}x{h2}): "
            f"aspect similarity {ar_score:.1f}%, structural byte signature {struct_sim:.1f}%."
        ),
    }


# ---------------------------------------------------------------------------
# OpenCV + CLIP Vision Engines
# ---------------------------------------------------------------------------
def analyze_image_features(image_abs_path: str) -> Dict[str, Any]:
    """
    Extract deterministic visual descriptors from an image:
    - Width, height, aspect ratio
    - Top 3 dominant colors (hex)
    - Edge density & brightness
    """
    if not image_abs_path or not os.path.isfile(image_abs_path):
        return {
            "has_image": False,
            "summary": "No image uploaded for this report.",
            "dominant_colors": [],
        }

    if not _OPENCV_AVAILABLE:
        return _pure_python_analyze(image_abs_path)

    img_bgr = cv2.imread(image_abs_path)
    if img_bgr is None:
        return {
            "has_image": False,
            "summary": "Uploaded file could not be decoded as a valid image.",
            "dominant_colors": [],
        }

    height, width = img_bgr.shape[:2]
    aspect_ratio = round(width / max(height, 1), 2)

    thumb = cv2.resize(img_bgr, (160, 160), interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
    pixels = img_rgb.reshape((-1, 3)).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    cv2.setRNGSeed(42)
    _, labels, centers = cv2.kmeans(
        pixels, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    counts = np.bincount(labels.flatten())
    sorted_idx = np.argsort(-counts)
    dominant_colors = [_rgb_to_hex(centers[idx].tolist()) for idx in sorted_idx]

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

    size = (256, 256)
    r1 = cv2.resize(img1, size, interpolation=cv2.INTER_AREA)
    r2 = cv2.resize(img2, size, interpolation=cv2.INTER_AREA)

    hsv1 = cv2.cvtColor(r1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(r2, cv2.COLOR_BGR2HSV)
    hist1 = cv2.calcHist([hsv1], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    hist2 = cv2.calcHist([hsv2], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist1, hist1)
    cv2.normalize(hist2, hist2)
    hsv_corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    hsv_score = max(0.0, min(1.0, (hsv_corr + 1.0) / 2.0)) * 100.0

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
    Uses CLIP + OpenCV when available, OpenCV locally, or Pure-Python Vision on <10 MB serverless.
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

    if not _OPENCV_AVAILABLE:
        return _pure_python_similarity(image_path_1, image_path_2)

    cv_result = _opencv_similarity(image_path_1, image_path_2)

    clip_model = _get_clip_model()
    if clip_model is not None and _PIL_AVAILABLE:
        try:
            pil1 = Image.open(image_path_1).convert("RGB")
            pil2 = Image.open(image_path_2).convert("RGB")
            emb = clip_model.encode([pil1, pil2], normalize_embeddings=True)
            cos_sim = float(sum(float(a) * float(b) for a, b in zip(emb[0], emb[1])))
            clip_score = max(0.0, min(100.0, ((cos_sim - 0.35) / 0.65) * 100.0))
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
