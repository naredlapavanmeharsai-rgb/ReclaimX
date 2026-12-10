"""
agents/workflow.py — Central Multi-Agent Orchestrator

Connects all four independent AI agents into unified workflows:
1. Image Analysis Agent (Agent 1)
2. Matching Agent (Agent 2)
3. Ownership Verification Agent (Agent 3)
4. Notification Agent (Agent 4)
"""

import os
from typing import Any, Dict, List

import database as db
from agents.image_agent import ImageAnalysisAgent
from agents.matching_agent import MatchingAgent
from agents.notification_agent import NotificationAgent
from agents.verification_agent import OwnershipVerificationAgent


class DetectiveWorkflow:
    """Central workflow orchestrating the 4-Agent Lost & Found AI pipeline."""

    def __init__(self):
        self.image_agent = ImageAnalysisAgent()
        self.matching_agent = MatchingAgent(image_agent=self.image_agent)
        self.verification_agent = OwnershipVerificationAgent()
        self.notification_agent = NotificationAgent()

    def get_system_ai_status(self) -> Dict[str, Any]:
        """Return live status of Vision & NLP engines for UI transparency."""
        vision = self.image_agent.status()
        text = self.matching_agent.status()
        summary = (
            "Hybrid Deep + CV/NLP"
            if (not vision["is_fallback"] and not text["is_fallback"])
            else "OpenCV + TF-IDF Active"
        )
        return {
            "vision_engine": vision["name"],
            "text_engine": text["name"],
            "vision_fallback": vision["is_fallback"],
            "text_fallback": text["is_fallback"],
            "summary_label": summary,
        }

    def analyze_uploaded_image(self, image_abs_path: str | None) -> Dict[str, Any]:
        """Run Agent 1 on a newly uploaded image."""
        return self.image_agent.analyze_image(image_abs_path)

    def process_report_matches(
        self,
        item_id: int,
        static_dir: str,
        db_path: str = db.DEFAULT_DB_PATH,
    ) -> List[Dict[str, Any]]:
        """
        Execute Agent 1 -> Agent 2 -> Agent 4 pipeline for a submitted or updated report.
        Returns ranked potential matches discovered for the report.
        """
        item = db.get_item_by_id(item_id, db_path)
        if not item:
            return []

        matches = self.matching_agent.match_item(item, static_dir=static_dir, db_path=db_path)
        for m in matches:
            self.notification_agent.notify_match_found(m, db_path=db_path)
        return matches

    def run_full_rescan(
        self,
        static_dir: str,
        db_path: str = db.DEFAULT_DB_PATH,
    ) -> int:
        """Re-evaluate all active lost items against active found items using current weights."""
        lost_items = db.get_candidate_items("lost", db_path)
        total_found_matches = 0
        for item in lost_items:
            matches = self.matching_agent.match_item(item, static_dir=static_dir, db_path=db_path)
            for m in matches:
                self.notification_agent.notify_match_found(m, db_path=db_path)
            total_found_matches += len(matches)
        return total_found_matches

    def get_verification_questions(self, match_row: Any) -> List[Dict[str, str]]:
        """Delegate question generation to Agent 3."""
        return self.verification_agent.generate_questions(match_row)

    def submit_verification(
        self,
        match_id: int,
        claimant_user_id: int,
        qa_list: List[Dict[str, str]],
        db_path: str = db.DEFAULT_DB_PATH,
    ) -> Dict[str, Any]:
        """Execute Agent 3 evaluation -> DB persistence -> Agent 4 notifications."""
        match_row = db.get_match_by_id(match_id, db_path)
        if not match_row:
            raise ValueError(f"Match {match_id} not found.")

        verdict = self.verification_agent.evaluate_answers(match_row, qa_list)
        ver_id = db.create_verification(
            match_id=match_id,
            claimant_user_id=claimant_user_id,
            qa_list=qa_list,
            verification_score=verdict["verification_score"],
            status=verdict["status"],
            evaluator_notes=verdict["evaluator_notes"],
            db_path=db_path,
        )
        self.notification_agent.notify_verification_submitted(
            match_row=match_row,
            claimant_user_id=claimant_user_id,
            verdict=verdict,
            db_path=db_path,
        )
        verdict["verification_id"] = ver_id
        return verdict

    def handle_manual_review(
        self,
        verification_id: int,
        reviewer_user_id: int,
        decision: str,
        db_path: str = db.DEFAULT_DB_PATH,
    ) -> Any:
        """Process manual approval/rejection and trigger Agent 4 notifications."""
        updated = db.review_verification_decision(
            verification_id=verification_id,
            reviewer_user_id=reviewer_user_id,
            decision=decision,
            db_path=db_path,
        )
        if updated:
            match_row = db.get_match_by_id(updated["match_id"], db_path)
            if match_row:
                self.notification_agent.notify_manual_review_decision(
                    match_row=match_row,
                    claimant_user_id=updated["claimant_user_id"],
                    decision=decision,
                    db_path=db_path,
                )
        return updated


# Shared singleton workflow instance
workflow = DetectiveWorkflow()

