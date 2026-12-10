"""
app.py — Flask Application Entry Point & Route Controllers
for The Lost & Found Detective.

Connects:
- Responsive HTML5/CSS3/JS frontend templates
- SQLite database operations (database.py)
- 4-Agent AI Workflow (agents/workflow.py)
"""

import json
import os
import tempfile
import uuid
from functools import wraps
from typing import Optional

from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

try:
    from PIL import Image
    _PIL_AVAILABLE = True
except ImportError:
    Image = None  # type: ignore
    _PIL_AVAILABLE = False

import database as db
from agents.workflow import workflow
from ai.image_similarity import parse_image_dimensions_stdlib
from demo_data import seed_demo_dataset

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "gif"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


def _allowed_filename(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _save_validated_image(file_storage, upload_dir: str) -> Optional[str]:
    """
    Validate extension, size, and actual image payload via Pillow before saving.
    Returns relative path 'uploads/<uuid>.<ext>' or None if no file uploaded.
    Raises ValueError on invalid image upload.
    """
    if not file_storage or not file_storage.filename:
        return None

    filename = file_storage.filename.strip()
    if not _allowed_filename(filename):
        raise ValueError("Unsupported file format. Allowed: PNG, JPG, JPEG, WEBP, GIF.")

    # Check content size safely
    file_storage.stream.seek(0, os.SEEK_END)
    size = file_storage.stream.tell()
    file_storage.stream.seek(0)
    if size > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded image exceeds the 5 MB size limit.")

    # Verify image integrity using Pillow (or stdlib binary header check in <10 MB serverless mode)
    if _PIL_AVAILABLE:
        try:
            img = Image.open(file_storage.stream)
            img.verify()
            file_storage.stream.seek(0)
        except Exception as exc:
            raise ValueError("The uploaded file is corrupted or not a valid image.") from exc
    else:
        raw = file_storage.stream.read()
        file_storage.stream.seek(0)
        if not parse_image_dimensions_stdlib(raw):
            raise ValueError("The uploaded file is corrupted or not a valid image.")

    ext = filename.rsplit(".", 1)[1].lower()
    os.makedirs(upload_dir, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    abs_path = os.path.join(upload_dir, unique_name)
    file_storage.save(abs_path)
    return f"uploads/{unique_name}"


def create_app(db_path: Optional[str] = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    is_vercel = bool(os.environ.get("VERCEL"))

    if db_path:
        app.config["DB_PATH"] = db_path
    elif is_vercel:
        vercel_tmp = os.path.join(tempfile.gettempdir(), "reclaimx")
        os.makedirs(vercel_tmp, exist_ok=True)
        app.config["DB_PATH"] = os.path.join(vercel_tmp, "reclaimx.db")
    else:
        app.config["DB_PATH"] = db.DEFAULT_DB_PATH

    app.config["STATIC_DIR"] = os.path.join(base_dir, "static")
    app.config["UPLOAD_DIR"] = (
        os.path.join(tempfile.gettempdir(), "reclaimx", "uploads")
        if is_vercel
        else os.path.join(app.config["STATIC_DIR"], "uploads")
    )
    app.config["SECRET_KEY"] = os.environ.get(
        "DETECTIVE_SECRET_KEY", "detective-dev-secret-key-change-in-prod"
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 1024 * 256

    os.makedirs(app.config["UPLOAD_DIR"], exist_ok=True)
    db.init_db(app.config["DB_PATH"])

    def _media_root() -> str:
        return os.path.dirname(os.path.abspath(app.config["UPLOAD_DIR"]))

    @app.route("/static/uploads/<path:filename>")
    def serve_uploaded_file(filename: str):
        return send_from_directory(app.config["UPLOAD_DIR"], filename)

    # -----------------------------------------------------------------------
    # Auth Helpers & Context Processor
    # -----------------------------------------------------------------------
    def get_current_user():
        uid = session.get("user_id")
        if not uid:
            return None
        return db.get_user_by_id(uid, app.config["DB_PATH"])

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not get_current_user():
                flash("Please sign in to access this feature.", "info")
                return redirect(url_for("login", next=request.path))
            return view(*args, **kwargs)

        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            user = get_current_user()
            if not user:
                flash("Please sign in as an administrator.", "info")
                return redirect(url_for("login", next=request.path))
            if user["role"] != "admin":
                flash("Administrator privileges are required for this page.", "danger")
                return redirect(url_for("dashboard"))
            return view(*args, **kwargs)

        return wrapped

    @app.context_processor
    def inject_globals():
        user = get_current_user()
        unread = (
            db.get_unread_notification_count(user["id"], app.config["DB_PATH"])
            if user
            else 0
        )
        return {
            "current_user": user,
            "unread_notifications_count": unread,
            "ai_status": workflow.get_system_ai_status(),
            "categories": db.CATEGORIES,
        }

    # -----------------------------------------------------------------------
    # Home Page
    # -----------------------------------------------------------------------
    @app.route("/")
    def index():
        db_file = app.config["DB_PATH"]
        stats = db.get_platform_stats(db_file)
        weights = db.get_matching_weights(db_file)
        recent_items = db.search_items(limit=6, db_path=db_file)
        return render_template(
            "index.html",
            stats=stats,
            weights=weights,
            recent_items=recent_items,
        )

    # -----------------------------------------------------------------------
    # Authentication & Profile
    # -----------------------------------------------------------------------
    @app.route("/register", methods=["GET", "POST"])
    def register():
        if get_current_user():
            return redirect(url_for("dashboard"))

        form_data = {}
        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            phone = request.form.get("phone", "").strip()
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")
            form_data = {"full_name": full_name, "email": email, "phone": phone}

            if len(full_name) < 2 or "@" not in email:
                flash("Please enter a valid full name and email address.", "danger")
            elif len(password) < 6:
                flash("Password must be at least 6 characters long.", "danger")
            elif password != confirm:
                flash("Passwords do not match.", "danger")
            elif db.get_user_by_email(email, app.config["DB_PATH"]):
                flash("An account with that email already exists.", "warning")
            else:
                uid = db.create_user(
                    full_name=full_name,
                    email=email,
                    phone=phone,
                    password_hash=generate_password_hash(password),
                    db_path=app.config["DB_PATH"],
                )
                session["user_id"] = uid
                flash("Welcome to ReclaimX! Your account is ready.", "success")
                return redirect(url_for("dashboard"))

        return render_template("register.html", form_data=form_data)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if get_current_user():
            return redirect(url_for("dashboard"))

        next_url = request.args.get("next") or request.form.get("next") or ""
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            user = db.get_user_by_email(email, app.config["DB_PATH"])
            if user and check_password_hash(user["password_hash"], password):
                session["user_id"] = user["id"]
                flash(f"Signed in as {user['full_name']}.", "success")
                if next_url and next_url.startswith("/"):
                    return redirect(next_url)
                return redirect(url_for("dashboard"))
            flash("Invalid email or password.", "danger")

        return render_template("login.html", next_url=next_url, demo_accounts=True)

    @app.route("/logout")
    def logout():
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("index"))

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        user = get_current_user()
        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            phone = request.form.get("phone", "").strip()
            new_pw = request.form.get("new_password", "")
            if len(full_name) < 2:
                flash("Full name must be at least 2 characters.", "danger")
            elif new_pw and len(new_pw) < 6:
                flash("New password must be at least 6 characters.", "danger")
            else:
                pw_hash = generate_password_hash(new_pw) if new_pw else None
                db.update_user_profile(
                    user["id"], full_name, phone, pw_hash, app.config["DB_PATH"]
                )
                flash("Profile updated successfully.", "success")
                return redirect(url_for("profile"))
        return render_template("profile.html")

    # -----------------------------------------------------------------------
    # Report Lost & Found Items
    # -----------------------------------------------------------------------
    def _handle_report_submission(report_type: str, template_name: str):
        user = get_current_user()
        form_data = {}
        if request.method == "POST":
            item_name = request.form.get("item_name", "").strip()
            category = request.form.get("category", "").strip()
            description = request.form.get("description", "").strip()
            event_date = request.form.get("event_date", "").strip()
            event_time = request.form.get("event_time", "").strip()
            location = request.form.get("location", "").strip()
            identifying_info = request.form.get("identifying_info", "").strip()
            form_data = {
                "item_name": item_name,
                "category": category,
                "description": description,
                "event_date": event_date,
                "event_time": event_time,
                "location": location,
                "identifying_info": identifying_info,
            }

            if len(item_name) < 3 or not category or len(description) < 10 or not event_date or len(location) < 3:
                flash("Please complete all required fields with sufficient detail.", "danger")
                return render_template(template_name, form_data=form_data)

            if report_type == "lost" and len(identifying_info) < 5:
                flash("Please add protected identifying information for ownership verification.", "danger")
                return render_template(template_name, form_data=form_data)

            # Duplicate submission guard
            duplicate = db.find_duplicate_item(
                user["id"],
                report_type,
                item_name,
                location,
                event_date,
                app.config["DB_PATH"],
            )
            if duplicate:
                flash(
                    "An active report with the same item name, location, and date already exists.",
                    "warning",
                )
                return redirect(url_for("item_detail", item_id=duplicate["id"]))

            # Validate & store uploaded image + Agent 1 visual analysis
            try:
                rel_image = _save_validated_image(
                    request.files.get("image"), app.config["UPLOAD_DIR"]
                )
            except ValueError as err:
                flash(str(err), "danger")
                return render_template(template_name, form_data=form_data)

            abs_image = (
                os.path.join(_media_root(), rel_image) if rel_image else None
            )
            visual_features = workflow.analyze_uploaded_image(abs_image)

            item_id = db.create_item(
                user_id=user["id"],
                report_type=report_type,
                item_name=item_name,
                category=category,
                description=description,
                identifying_info=identifying_info,
                image_path=rel_image or "",
                visual_features=visual_features,
                location=location,
                event_date=event_date,
                event_time=event_time,
                db_path=app.config["DB_PATH"],
            )

            # Run Agent 2 (Matching) + Agent 4 (Notification)
            found_matches = workflow.process_report_matches(
                item_id, static_dir=_media_root(), db_path=app.config["DB_PATH"]
            )
            if found_matches:
                flash(
                    f"Report submitted! ReclaimX AI discovered {len(found_matches)} potential match(es).",
                    "success",
                )
                return redirect(url_for("matches", item_id=item_id))

            flash(
                "Report submitted! No matches above threshold yet — Agent 4 will notify you when a match appears.",
                "info",
            )
            return redirect(url_for("item_detail", item_id=item_id))

        return render_template(template_name, form_data=form_data)

    @app.route("/report-lost", methods=["GET", "POST"])
    @login_required
    def report_lost():
        return _handle_report_submission("lost", "report_lost.html")

    @app.route("/report-found", methods=["GET", "POST"])
    @login_required
    def report_found():
        return _handle_report_submission("found", "report_found.html")

    # -----------------------------------------------------------------------
    # Search, Item Detail, Edit & Delete
    # -----------------------------------------------------------------------
    @app.route("/search")
    def search():
        filters = {
            "q": request.args.get("q", "").strip(),
            "report_type": request.args.get("report_type", "").strip(),
            "category": request.args.get("category", "").strip(),
            "location": request.args.get("location", "").strip(),
            "date": request.args.get("date", "").strip(),
        }
        items = db.search_items(
            q=filters["q"],
            report_type=filters["report_type"],
            category=filters["category"],
            location=filters["location"],
            event_date=filters["date"],
            db_path=app.config["DB_PATH"],
        )
        return render_template("search.html", items=items, filters=filters)

    @app.route("/item/<int:item_id>")
    def item_detail(item_id: int):
        item = db.get_item_by_id(item_id, app.config["DB_PATH"])
        if not item:
            abort(404)

        user = get_current_user()
        can_manage = bool(
            user and (user["id"] == item["user_id"] or user["role"] == "admin")
        )
        visual_summary = {}
        try:
            visual_summary = json.loads(item["visual_features_json"] or "{}")
        except json.JSONDecodeError:
            visual_summary = {}

        item_matches = db.get_matches(item_id=item_id, db_path=app.config["DB_PATH"])
        return render_template(
            "item_detail.html",
            item=item,
            can_manage=can_manage,
            visual_summary=visual_summary,
            item_matches=item_matches,
        )

    @app.route("/item/<int:item_id>/edit", methods=["GET", "POST"])
    @login_required
    def edit_item(item_id: int):
        item = db.get_item_by_id(item_id, app.config["DB_PATH"])
        if not item:
            abort(404)

        user = get_current_user()
        if user["id"] != item["user_id"] and user["role"] != "admin":
            flash("You do not have permission to edit this report.", "danger")
            return redirect(url_for("item_detail", item_id=item_id))

        if request.method == "POST":
            item_name = request.form.get("item_name", "").strip()
            category = request.form.get("category", "").strip()
            description = request.form.get("description", "").strip()
            event_date = request.form.get("event_date", "").strip()
            event_time = request.form.get("event_time", "").strip()
            location = request.form.get("location", "").strip()
            identifying_info = request.form.get("identifying_info", "").strip()
            status = request.form.get("status", item["status"])
            if status not in ("open", "matched", "recovered"):
                status = item["status"]

            if len(item_name) < 3 or len(description) < 10 or not event_date or len(location) < 3:
                flash("Please fill in all required fields accurately.", "danger")
                return render_template("edit_item.html", item=item)

            new_rel_img = None
            new_visual = None
            file_obj = request.files.get("image")
            if file_obj and file_obj.filename:
                try:
                    new_rel_img = _save_validated_image(file_obj, app.config["UPLOAD_DIR"])
                    abs_img = os.path.join(_media_root(), new_rel_img)
                    new_visual = workflow.analyze_uploaded_image(abs_img)
                except ValueError as err:
                    flash(str(err), "danger")
                    return render_template("edit_item.html", item=item)

            db.update_item(
                item_id=item_id,
                item_name=item_name,
                category=category,
                description=description,
                identifying_info=identifying_info,
                location=location,
                event_date=event_date,
                event_time=event_time,
                status=status,
                image_path=new_rel_img,
                visual_features=new_visual,
                db_path=app.config["DB_PATH"],
            )
            workflow.process_report_matches(
                item_id, static_dir=_media_root(), db_path=app.config["DB_PATH"]
            )
            flash("Report updated and AI matches refreshed.", "success")
            return redirect(url_for("item_detail", item_id=item_id))

        return render_template("edit_item.html", item=item)

    @app.route("/item/<int:item_id>/delete", methods=["POST"])
    @login_required
    def delete_item(item_id: int):
        item = db.get_item_by_id(item_id, app.config["DB_PATH"])
        if not item:
            abort(404)

        user = get_current_user()
        if user["id"] != item["user_id"] and user["role"] != "admin":
            flash("You do not have permission to delete this report.", "danger")
            return redirect(url_for("item_detail", item_id=item_id))

        db.delete_item(item_id, app.config["DB_PATH"])
        flash("Report deleted successfully.", "success")
        return redirect(url_for("dashboard"))

    @app.route("/item/<int:item_id>/rescan", methods=["POST"])
    @login_required
    def rescan_item(item_id: int):
        found_matches = workflow.process_report_matches(
            item_id, static_dir=_media_root(), db_path=app.config["DB_PATH"]
        )
        flash(
            f"AI re-scan completed. Found {len(found_matches)} potential match(es).",
            "info",
        )
        return redirect(url_for("matches", item_id=item_id))

    # -----------------------------------------------------------------------
    # User Dashboard & Notifications & Weights
    # -----------------------------------------------------------------------
    @app.route("/dashboard")
    @login_required
    def dashboard():
        user = get_current_user()
        db_file = app.config["DB_PATH"]
        return render_template(
            "dashboard.html",
            user_stats=db.get_user_stats(user["id"], db_file),
            platform_stats=db.get_platform_stats(db_file),
            my_items=db.get_items_by_user(user["id"], db_file),
            notifications=db.get_notifications_for_user(user["id"], db_file),
            verifications=db.get_verifications_for_user(user["id"], db_file),
            weights=db.get_matching_weights(db_file),
        )

    @app.route("/dashboard/weights", methods=["POST"])
    @login_required
    def update_weights():
        try:
            w_img = int(request.form.get("image_weight", 40))
            w_desc = int(request.form.get("description_weight", 30))
            w_loc = int(request.form.get("location_weight", 20))
            w_date = int(request.form.get("date_weight", 10))
            if min(w_img, w_desc, w_loc, w_date) < 0 or (w_img + w_desc + w_loc + w_date) != 100:
                raise ValueError("Weights must be non-negative integers summing to 100%.")
            db.save_matching_weights(
                w_img, w_desc, w_loc, w_date, app.config["DB_PATH"]
            )
            workflow.run_full_rescan(
                static_dir=_media_root(), db_path=app.config["DB_PATH"]
            )
            flash("AI matching weights updated and all matches re-scored.", "success")
        except ValueError as err:
            flash(str(err), "danger")
        return redirect(url_for("dashboard"))

    @app.route("/notifications/<int:notif_id>/read", methods=["POST"])
    @login_required
    def mark_notification_read(notif_id: int):
        user = get_current_user()
        db.mark_notification_read(notif_id, user["id"], app.config["DB_PATH"])
        return redirect(url_for("dashboard") + "#notifications")

    @app.route("/notifications/read-all", methods=["POST"])
    @login_required
    def mark_all_notifications_read():
        user = get_current_user()
        db.mark_all_notifications_read(user["id"], app.config["DB_PATH"])
        flash("All notifications marked as read.", "info")
        return redirect(url_for("dashboard") + "#notifications")

    # -----------------------------------------------------------------------
    # AI Match Results & Ownership Verification
    # -----------------------------------------------------------------------
    @app.route("/matches")
    def matches():
        item_id = request.args.get("item_id", type=int)
        db_file = app.config["DB_PATH"]
        focus_item = db.get_item_by_id(item_id, db_file) if item_id else None
        match_cards = db.get_matches(item_id=item_id, db_path=db_file)
        weights = db.get_matching_weights(db_file)
        return render_template(
            "matches.html",
            match_cards=match_cards,
            focus_item=focus_item,
            weights=weights,
        )

    @app.route("/matches/rescan-all", methods=["POST"])
    @login_required
    def rescan_all():
        total = workflow.run_full_rescan(
            static_dir=_media_root(), db_path=app.config["DB_PATH"]
        )
        flash(f"Full AI scan completed across open reports ({total} match evaluation(s)).", "success")
        return redirect(url_for("matches"))

    @app.route("/verify/<int:match_id>", methods=["GET", "POST"])
    def verify_ownership(match_id: int):
        db_file = app.config["DB_PATH"]
        match_row = db.get_match_by_id(match_id, db_file)
        if not match_row:
            abort(404)

        user = get_current_user()
        can_review = bool(
            user
            and (
                user["role"] == "admin"
                or user["id"] in (match_row["lost_user_id"], match_row["found_user_id"])
            )
        )

        questions = workflow.get_verification_questions(match_row)

        if request.method == "POST":
            if not user:
                flash("Please sign in to submit an ownership verification claim.", "info")
                return redirect(url_for("login", next=request.path))

            keys = request.form.getlist("question_keys")
            prompts = request.form.getlist("question_prompts")
            answers = request.form.getlist("answers")

            qa_list = []
            for k, p, a in zip(keys, prompts, answers):
                qa_list.append({"key": k, "prompt": p, "answer": a.strip()})

            if not qa_list or any(len(q["answer"]) < 2 for q in qa_list):
                flash("Please answer all verification questions before submitting.", "danger")
                return redirect(url_for("verify_ownership", match_id=match_id))

            verdict = workflow.submit_verification(
                match_id=match_id,
                claimant_user_id=user["id"],
                qa_list=qa_list,
                db_path=db_file,
            )

            if verdict["status"] == "verified":
                flash(
                    f"Ownership Verified ({verdict['verification_score']:.1f}%)! Both reports are now marked Recovered.",
                    "success",
                )
            elif verdict["status"] == "needs_review":
                flash(
                    f"Verification score {verdict['verification_score']:.1f}%: flagged for manual review by owner/admin.",
                    "warning",
                )
            else:
                flash(
                    f"Verification score {verdict['verification_score']:.1f}% did not match protected details.",
                    "danger",
                )
            return redirect(url_for("verify_ownership", match_id=match_id))

        raw_attempts = db.get_verifications_for_match(match_id, db_file)
        attempts = []
        for row in raw_attempts:
            item_dict = dict(row)
            try:
                item_dict["parsed_qa"] = json.loads(row["questions_answers_json"] or "[]")
            except json.JSONDecodeError:
                item_dict["parsed_qa"] = []
            attempts.append(item_dict)

        return render_template(
            "verify.html",
            match=match_row,
            questions=questions,
            attempts=attempts,
            can_review=can_review,
        )

    @app.route("/verify/review/<int:verification_id>/<decision>", methods=["POST"])
    @login_required
    def review_verification(verification_id: int, decision: str):
        if decision not in ("approve", "reject"):
            abort(400)

        db_file = app.config["DB_PATH"]
        user = get_current_user()
        conn = db.get_connection(db_file)
        ver = conn.execute(
            "SELECT * FROM verifications WHERE id = ?", (verification_id,)
        ).fetchone()
        conn.close()
        if not ver:
            abort(404)

        match_row = db.get_match_by_id(ver["match_id"], db_file)
        if not match_row:
            abort(404)

        if user["role"] != "admin" and user["id"] not in (
            match_row["lost_user_id"],
            match_row["found_user_id"],
        ):
            flash("Only the item owner, finder, or admin can review this claim.", "danger")
            return redirect(url_for("verify_ownership", match_id=ver["match_id"]))

        workflow.handle_manual_review(
            verification_id=verification_id,
            reviewer_user_id=user["id"],
            decision=decision,
            db_path=db_file,
        )
        flash(
            "Ownership approved and item marked as Recovered!"
            if decision == "approve"
            else "Ownership claim rejected.",
            "success" if decision == "approve" else "info",
        )
        return redirect(url_for("verify_ownership", match_id=ver["match_id"]))

    # -----------------------------------------------------------------------
    # Admin Console & Demo Dataset Loader
    # -----------------------------------------------------------------------
    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        db_file = app.config["DB_PATH"]
        return render_template(
            "admin.html",
            stats=db.get_platform_stats(db_file),
            all_items=db.search_items(limit=200, db_path=db_file),
            all_verifications=db.get_all_verifications(db_file),
        )

    @app.route("/admin/seed-demo", methods=["POST"])
    @admin_required
    def admin_seed_demo():
        created = seed_demo_dataset(
            static_dir=app.config["STATIC_DIR"],
            upload_dir=app.config["UPLOAD_DIR"],
            db_path=app.config["DB_PATH"],
        )
        if created > 0:
            flash(
                f"Loaded {created} clearly labeled [DEMO] items and executed the 4-Agent AI pipeline!",
                "success",
            )
        else:
            flash("Demo dataset is already loaded.", "info")
        return redirect(url_for("admin_dashboard"))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)

