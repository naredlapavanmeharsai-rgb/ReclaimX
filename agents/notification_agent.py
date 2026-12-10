"""
agents/notification_agent.py — Agent 4: Notification Agent

Responsibilities:
- Notify both the lost-item reporter and the found-item reporter when potential matches are found.
- Notify both parties when an ownership verification attempt is submitted, approved, or rejected.
- Avoid duplicate spam notifications for unchanged matches.
"""

from typing import Any, Dict

import database as db


class NotificationAgent:
    """Agent 4: Dispatches dashboard notifications to owners and finders."""

    name = "Notification Agent"

    def notify_match_found(
        self,
        match_info: Dict[str, Any],
        db_path: str = db.DEFAULT_DB_PATH,
    ) -> None:
        """Notify both the lost-item owner and the finder about a potential AI match."""
        if not match_info.get("is_new"):
            return

        match_id = match_info["match_id"]
        score = match_info["overall_score"]
        lost_name = match_info["lost_name"]
        found_name = match_info["found_name"]
        lost_uid = match_info["lost_user_id"]
        found_uid = match_info["found_user_id"]

        db.create_notification(
            user_id=lost_uid,
            match_id=match_id,
            title=f"Potential Match Found ({score:.1f}/100)",
            message=(
                f"Our AI agents matched your lost item '{lost_name}' with found report "
                f"'{found_name}'. Open AI Matches to review and verify ownership."
            ),
            db_path=db_path,
        )

        if found_uid != lost_uid:
            db.create_notification(
                user_id=found_uid,
                match_id=match_id,
                title=f"Possible Owner Identified ({score:.1f}/100)",
                message=(
                    f"Your found item '{found_name}' matched lost report '{lost_name}'. "
                    "We will alert you once ownership verification is completed."
                ),
                db_path=db_path,
            )

    def notify_verification_submitted(
        self,
        match_row: Any,
        claimant_user_id: int,
        verdict: Dict[str, Any],
        db_path: str = db.DEFAULT_DB_PATH,
    ) -> None:
        """Notify relevant users when an ownership verification attempt occurs."""
        match_id = match_row["id"]
        status = verdict["status"]
        score = verdict["verification_score"]
        lost_name = match_row["lost_name"]

        if status == "verified":
            title = f"Ownership Verified — '{lost_name}' Recovered!"
            msg_owner = (
                f"Ownership verification passed ({score:.1f}%). "
                f"'{lost_name}' and its matched found report are now marked Recovered."
            )
        elif status == "needs_review":
            title = f"Manual Review Needed for '{lost_name}'"
            msg_owner = (
                f"A claimant submitted verification answers ({score:.1f}% alignment). "
                "Please review their answers and approve or reject recovery."
            )
        else:
            title = f"Verification Mismatch for '{lost_name}'"
            msg_owner = (
                f"A verification attempt scored {score:.1f}% and did not meet the threshold."
            )

        notified = set()
        for uid in (match_row["lost_user_id"], match_row["found_user_id"], claimant_user_id):
            if uid and uid not in notified:
                db.create_notification(
                    user_id=uid,
                    match_id=match_id,
                    title=title,
                    message=msg_owner,
                    db_path=db_path,
                )
                notified.add(uid)

    def notify_manual_review_decision(
        self,
        match_row: Any,
        claimant_user_id: int,
        decision: str,
        db_path: str = db.DEFAULT_DB_PATH,
    ) -> None:
        """Notify owner, finder, and claimant of a manual review decision."""
        match_id = match_row["id"]
        lost_name = match_row["lost_name"]
        if decision == "approve":
            title = f"Recovery Confirmed: '{lost_name}'"
            message = (
                f"Manual review approved ownership for '{lost_name}'. "
                "Both reports are now marked as Recovered."
            )
        else:
            title = f"Claim Rejected: '{lost_name}'"
            message = (
                f"The submitted ownership claim for '{lost_name}' was rejected during review."
            )

        for uid in {match_row["lost_user_id"], match_row["found_user_id"], claimant_user_id}:
            if uid:
                db.create_notification(
                    user_id=uid,
                    match_id=match_id,
                    title=title,
                    message=message,
                    db_path=db_path,
                )

