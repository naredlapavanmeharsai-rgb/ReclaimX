"""
agents/image_agent.py — Agent 1: Image Analysis Agent

Responsibilities:
- Validate and analyze uploaded item images.
- Extract useful visual descriptors (dominant color palette, edge density, luminance, dimensions).
- Compare image pairs for visual similarity using CLIP (when available) or OpenCV fallback.
"""

import os
from typing import Any, Dict, Optional

from ai.image_similarity import (
    analyze_image_features,
    compute_image_similarity,
    get_vision_engine_status,
)


class ImageAnalysisAgent:
    """Agent 1: Extracts visual features and computes image similarity."""

    name = "Image Analysis Agent"

    def analyze_image(self, image_abs_path: Optional[str]) -> Dict[str, Any]:
        """Analyze a single item image and return structured visual metadata."""
        if not image_abs_path:
            return {
                "has_image": False,
                "summary": "No image uploaded for this report.",
                "dominant_colors": [],
            }
        return analyze_image_features(image_abs_path)

    def compare_images(
        self,
        lost_image_rel_path: Optional[str],
        found_image_rel_path: Optional[str],
        static_dir: str,
    ) -> Dict[str, Any]:
        """Compare a lost item image and a found item image given their relative static paths."""
        abs1 = (
            os.path.join(static_dir, lost_image_rel_path)
            if lost_image_rel_path
            else None
        )
        abs2 = (
            os.path.join(static_dir, found_image_rel_path)
            if found_image_rel_path
            else None
        )
        return compute_image_similarity(abs1, abs2)

    def status(self) -> Dict[str, Any]:
        """Return active vision engine status."""
        return get_vision_engine_status()

