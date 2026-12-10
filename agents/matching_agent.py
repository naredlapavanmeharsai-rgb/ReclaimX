"""
agents/matching_agent.py — Agent 2: Multi-Modal Matching Agent

Responsibilities:
- Compare lost reports against found reports.
- Combine Image (40%), Description (30%), Location (20%), and Date (10%) scores (configurable).
- Rank candidate matches descending by overall score (0..100).
- Generate clear, human-readable explanations for how every score was computed.
"""

from typing import Any, Dict, List

import database as db
from agents.image_agent import ImageAnalysisAgent
from ai.text_similarity import (
    compute_date_similarity,
    compute_location_similarity,
    compute_text_similarity,
    get_text_engine_status,
)


class MatchingAgent:
    """Agent 2: Evaluates lost-vs-found pairs and persists ranked potential matches."""

    name = "Matching Agent"
    MIN_MATCH_THRESHOLD = 28.0

    def __init__(self, image_agent: ImageAnalysisAgent | None = None):
        self.image_agent = image_agent or ImageAnalysisAgent()

    @staticmethod
    def confidence_for_score(overall_score: float) -> str:
        if overall_score >= 72.0:
            return "High Confidence"
        if overall_score >= 50.0:
            return "Moderate Confidence"
        return "Possible Match"

    def score_pair(
        self,
        lost_item: Any,
        found_item: Any,
        weights: Dict[str, int],
        static_dir: str,
    ) -> Dict[str, Any]:
        """Compute detailed modality scores and weighted overall score (0..100)."""
        img_res = self.image_agent.compare_images(
            lost_item["image_path"], found_item["image_path"], static_dir
        )
        txt_res = compute_text_similarity(
            lost_item["item_name"],
            lost_item["description"],
            lost_item["category"],
            found_item["item_name"],
            found_item["description"],
            found_item["category"],
        )
        loc_res = compute_location_similarity(
            lost_item["location"], found_item["location"]
        )
        date_res = compute_date_similarity(
            lost_item["event_date"],
            lost_item["event_time"],
            found_item["event_date"],
            found_item["event_time"],
        )

        w_img = weights["image"] / 100.0
        w_desc = weights["description"] / 100.0
        w_loc = weights["location"] / 100.0
        w_date = weights["date"] / 100.0

        overall = round(
            w_img * img_res["score"]
            + w_desc * txt_res["score"]
            + w_loc * loc_res["score"]
            + w_date * date_res["score"],
            2,
        )
        confidence = self.confidence_for_score(overall)

        explanation = (
            f"Weighted total {overall:.1f}/100 = "
            f"{weights['image']}% Image ({img_res['score']:.1f}% via {img_res['engine']}) + "
            f"{weights['description']}% Text ({txt_res['score']:.1f}% via {txt_res['engine']}) + "
            f"{weights['location']}% Location ({loc_res['score']:.1f}%) + "
            f"{weights['date']}% Date ({date_res['score']:.1f}%). "
            f"{date_res['details']}"
        )

        return {
            "lost_item_id": lost_item["id"],
            "found_item_id": found_item["id"],
            "image_score": img_res["score"],
            "description_score": txt_res["score"],
            "location_score": loc_res["score"],
            "date_score": date_res["score"],
            "overall_score": overall,
            "confidence_label": confidence,
            "explanation": explanation,
        }

    def match_item(
        self,
        item: Any,
        static_dir: str,
        db_path: str = db.DEFAULT_DB_PATH,
    ) -> List[Dict[str, Any]]:
        """
        Compare a given item (lost or found) against all non-recovered opposite-type items.
        Persist matches meeting MIN_MATCH_THRESHOLD and return them sorted best-first.
        """
        if item["status"] == "recovered":
            return []

        weights = db.get_matching_weights(db_path)
        opposite_type = "found" if item["report_type"] == "lost" else "lost"
        candidates = db.get_candidate_items(opposite_type, db_path)

        saved_matches: List[Dict[str, Any]] = []
        for cand in candidates:
            # Skip comparing a user's own lost & found if needed? Allow it for single-user testing,
            # while still keeping distinct items.
            if item["report_type"] == "lost":
                lost_item, found_item = item, cand
            else:
                lost_item, found_item = cand, item

            scored = self.score_pair(lost_item, found_item, weights, static_dir)
            if scored["overall_score"] >= self.MIN_MATCH_THRESHOLD:
                res = db.upsert_match(
                    lost_item_id=scored["lost_item_id"],
                    found_item_id=scored["found_item_id"],
                    image_score=scored["image_score"],
                    description_score=scored["description_score"],
                    location_score=scored["location_score"],
                    date_score=scored["date_score"],
                    overall_score=scored["overall_score"],
                    confidence_label=scored["confidence_label"],
                    explanation=scored["explanation"],
                    db_path=db_path,
                )
                scored["match_id"] = res["id"]
                scored["is_new"] = res["is_new"]
                scored["lost_user_id"] = lost_item["user_id"]
                scored["found_user_id"] = found_item["user_id"]
                scored["lost_name"] = lost_item["item_name"]
                scored["found_name"] = found_item["item_name"]
                saved_matches.append(scored)

        saved_matches.sort(key=lambda x: x["overall_score"], reverse=True)
        return saved_matches

    @staticmethod
    def status() -> Dict[str, Any]:
        return get_text_engine_status()

