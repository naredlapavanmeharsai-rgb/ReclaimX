"""
agents/verification_agent.py — Agent 3: Ownership Verification Agent

Responsibilities:
- Generate category-appropriate ownership verification questions.
- Evaluate claimant answers against protected private identifying_info stored in the database.
- Never reveal stored private details prior to verification.
- Flag borderline matches for manual owner/admin review instead of blindly approving.
"""

import re
from difflib import SequenceMatcher
from typing import Any, Dict, List

from ai.text_similarity import _tfidf_similarity


class OwnershipVerificationAgent:
    """Agent 3: Privacy-preserving ownership challenge generator & evaluator."""

    name = "Ownership Verification Agent"

    CATEGORY_QUESTIONS = {
        "Electronics": [
            {
                "key": "brand_model",
                "prompt": "What is the brand and/or model of the device?",
                "placeholder": "e.g., Dell XPS 13, Apple iPhone 14, Sony WH-1000XM5",
            },
            {
                "key": "color_finish",
                "prompt": "What is the exact color, case, or finish?",
                "placeholder": "e.g., Space Gray with matte black protective sleeve",
            },
            {
                "key": "unique_marks",
                "prompt": "Describe any unique stickers, engravings, scratches, lockscreen, or serial clue:",
                "placeholder": "e.g., NASA & Python stickers on lid, or last 4 digits of serial",
            },
        ],
        "Wallet & Keys": [
            {
                "key": "brand_material",
                "prompt": "What is the material, brand, or key type?",
                "placeholder": "e.g., Brown leather Fossil bifold, or Toyota fob with brass key",
            },
            {
                "key": "color_design",
                "prompt": "What is the approximate color and any pattern?",
                "placeholder": "e.g., Dark brown with blue stitching",
            },
            {
                "key": "contents_marks",
                "prompt": "Name specific contents, cards, keychain tags, or distinguishing marks inside:",
                "placeholder": "e.g., Campus ID for Alex, metro card, red carabiner",
            },
        ],
        "Bags & Luggage": [
            {
                "key": "brand_style",
                "prompt": "What is the bag brand or style?",
                "placeholder": "e.g., North Face Borealis backpack",
            },
            {
                "key": "color_trim",
                "prompt": "What is the main color and zipper/strap accent color?",
                "placeholder": "e.g., Navy blue with neon orange zipper pulls",
            },
            {
                "key": "contents_marks",
                "prompt": "What items were inside or what pins/patches/marks are on it?",
                "placeholder": "e.g., Green water bottle in side pocket, robotics club pin",
            },
        ],
    }

    DEFAULT_QUESTIONS = [
        {
            "key": "brand_make",
            "prompt": "What is the brand, make, or manufacturer (if applicable)?",
            "placeholder": "e.g., Apple, Nike, Seiko, or 'Unbranded'",
        },
        {
            "key": "color_appearance",
            "prompt": "What is the exact color and approximate size/material?",
            "placeholder": "e.g., Matte black aluminum, medium size",
        },
        {
            "key": "unique_identifying",
            "prompt": "What unique marks, contents, engravings, or hidden details prove ownership?",
            "placeholder": "Describe something only the true owner would know",
        },
    ]

    def generate_questions(self, match_row: Any) -> List[Dict[str, str]]:
        """
        Build verification questions tailored to the item's category without leaking private info.
        """
        category = match_row["lost_category"] or match_row["found_category"] or "Other"
        questions = list(self.CATEGORY_QUESTIONS.get(category, self.DEFAULT_QUESTIONS))

        # Inspect private hints ONLY to decide if an extra prompt is helpful — never expose text!
        private_text = (
            f"{match_row['lost_identifying_info'] or ''} "
            f"{match_row['found_identifying_info'] or ''}"
        ).lower()

        if any(tok in private_text for tok in ("serial", "engraved", "initials", "name", "id")):
            questions.append(
                {
                    "key": "serial_or_name",
                    "prompt": "If there is an engraving, name, or serial/ID code on the item, what is it (or last 4 characters)?",
                    "placeholder": "e.g., Initials A.R. or serial ending 9421",
                }
            )
        return questions

    @staticmethod
    def _extract_keywords(text: str) -> set:
        words = re.findall(r"[a-z0-9]+", (text or "").lower())
        stop = {
            "the", "a", "an", "and", "or", "with", "on", "in", "at", "to",
            "of", "is", "has", "it", "my", "color", "brand", "stickers",
            "marks", "none", "unknown",
        }
        return {w for w in words if w not in stop and len(w) > 1}

    def evaluate_answers(
        self,
        match_row: Any,
        qa_list: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """
        Compare claimant answers against protected identifying_info + private item details.
        Returns:
          - verification_score (0..100)
          - status ('verified', 'needs_review', or 'rejected')
          - evaluator_notes (safe explanation without leaking secret values)
        """
        claimant_combined = " ".join(item.get("answer", "") for item in qa_list).strip()
        if not claimant_combined:
            return {
                "verification_score": 0.0,
                "status": "rejected",
                "evaluator_notes": "No verification answers were provided.",
            }

        # Reference protected knowledge from the lost item (primary) and found item (secondary)
        protected_parts = [
            match_row["lost_identifying_info"] or "",
            match_row["found_identifying_info"] or "",
        ]
        # Also include public name/description as weak baseline context when private field is sparse
        protected_text = " ".join(p for p in protected_parts if p.strip()).strip()
        reference_text = (
            protected_text
            if protected_text
            else f"{match_row['lost_name']} {match_row['lost_description']}"
        )

        ref_keywords = self._extract_keywords(reference_text)
        ans_keywords = self._extract_keywords(claimant_combined)

        # 1. Keyword recall against protected details (how many secret clues did claimant mention?)
        if ref_keywords:
            matched_kw = ref_keywords & ans_keywords
            # Exact token recall + fuzzy token matches (for slight spelling differences)
            fuzzy_hits = 0.0
            for rk in ref_keywords:
                if rk in matched_kw:
                    fuzzy_hits += 1.0
                elif any(SequenceMatcher(None, rk, ak).ratio() >= 0.82 for ak in ans_keywords):
                    fuzzy_hits += 0.8
            keyword_recall = min(1.0, fuzzy_hits / max(1, min(len(ref_keywords), 6))) * 100.0
        else:
            keyword_recall = 50.0

        # 2. TF-IDF + character n-gram similarity
        tfidf_sim = _tfidf_similarity(claimant_combined, reference_text)

        # 3. Direct sequence similarity boost for concise answers (e.g., serial digits / brand)
        seq_score = SequenceMatcher(
            None, claimant_combined.lower(), reference_text.lower()
        ).ratio() * 100.0

        verification_score = round(
            min(100.0, 0.55 * keyword_recall + 0.35 * tfidf_sim + 0.10 * seq_score),
            2,
        )

        if verification_score >= 65.0:
            status = "verified"
            notes = (
                f"Strong ownership alignment ({verification_score:.1f}%). "
                "Claimant details matched protected identifying records."
            )
        elif verification_score >= 38.0:
            status = "needs_review"
            notes = (
                f"Partial alignment ({verification_score:.1f}%). "
                "Flagged for manual review by the item reporter or administrator."
            )
        else:
            status = "rejected"
            notes = (
                f"Low alignment ({verification_score:.1f}%) with protected identifying details. "
                "Item remains protected; manual review is still available if needed."
            )

        return {
            "verification_score": verification_score,
            "status": status,
            "evaluator_notes": notes,
        }

