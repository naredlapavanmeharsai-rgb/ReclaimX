# ReclaimX — AI-Powered Lost & Found Platform (*Lost Today. Found Tomorrow.*)

An end-to-end, AI-powered Lost & Found web platform built with **Flask**, **SQLite**, **OpenCV**, **NumPy**, and optional **Sentence Transformers / CLIP** deep learning models.

Designed to help campuses and communities reunite people with lost belongings using multi-modal matching (image + description + location + date) and privacy-preserving ownership verification.

---

## 1. Key Features

- **Modern Startup UI**: Dark navy, crisp white, and indigo/purple accents with responsive layouts for desktop, tablet, and mobile.
- **Complete User Flows**:
  - Registration, Login, Logout, and Profile Management (secure `werkzeug.security` password hashing).
  - Report Lost Item & Report Found Item forms with drag-and-drop image upload, live preview, client/server validation, and duplicate report prevention.
  - Search & Filter Items by keyword, type (Lost/Found), category, location, and date.
  - User Dashboard with personal/platform KPIs, notifications, configurable AI scoring weights, and report management (Edit/Delete).
  - AI Match Results page with side-by-side image comparison, modality sub-score bars, and score explanations.
  - Privacy-Preserving Ownership Verification flow (never exposes private identifying clues before verification) + manual owner/admin review.
  - Admin Console with full report/verification management and a one-click **Load Demo Test Dataset** button.

---

## 2. Multi-Agent AI Architecture

Four independent Python agents in `agents/` collaborate through `agents/workflow.py`:

1. **Agent 1 — Image Analysis Agent (`agents/image_agent.py`)**
   - Uses OpenCV to extract image resolution, aspect ratio, dominant RGB hex color palette (K-means), edge density, and luminance.
   - Compares image pairs via **CLIP (`clip-ViT-B-32`)** when `sentence-transformers` is installed, or falls back deterministically to **OpenCV (HSV Color Histogram + ORB Keypoints + Structural Similarity)**.
2. **Agent 2 — Matching Agent (`agents/matching_agent.py`)**
   - Evaluates lost vs. found items across four weighted modalities (configurable in Dashboard, summing to 100%):
     - **Image Similarity**: 40%
     - **Description & Name Similarity**: 30% (`SentenceTransformer` `'all-MiniLM-L6-v2'` or **TF-IDF Word + Character N-Gram Fallback**)
     - **Location Similarity**: 20% (keyword Jaccard + sequence matching)
     - **Date & Time Proximity**: 10% (time-window decay)
   - Formula:
     $$\text{Overall Score} = 0.40 \times \text{Image} + 0.30 \times \text{Description} + 0.20 \times \text{Location} + 0.10 \times \text{Date}$$
   - **Important Safeguard**: A high score ranks potential matches — it is **never** treated as proof of ownership.
3. **Agent 3 — Ownership Verification Agent (`agents/verification_agent.py`)**
   - Generates category-specific verification questions (brand/model, color/finish, unique marks/serial clues).
   - Evaluates claimant responses against hidden `identifying_info` stored privately in SQLite without exposing secret clues.
   - Outputs `verified` ($\ge 65\%$), `needs_review` ($38\%\text{--}64.9\%$), or `rejected` ($< 38\%$).
4. **Agent 4 — Notification Agent (`agents/notification_agent.py`)**
   - Dispatches dashboard notifications to **both** the lost-item owner and the finder when potential matches or verification updates occur.

---

## 3. Project Structure

```text
lost_found_detective/
├── app.py                     # Flask application & route controllers
├── database.py                # SQLite schema, connection manager & CRUD helpers
├── demo_data.py               # Optional clearly labeled [DEMO] test dataset generator
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation & evaluation guide
├── agents/
│   ├── image_agent.py         # Agent 1: Image Analysis Agent
│   ├── matching_agent.py      # Agent 2: Multi-Modal Matching Agent
│   ├── verification_agent.py  # Agent 3: Ownership Verification Agent
│   ├── notification_agent.py  # Agent 4: Notification Agent
│   └── workflow.py            # Central Multi-Agent Orchestrator
├── ai/
│   ├── image_similarity.py    # CLIP + OpenCV (HSV, ORB, Edge) engine
│   └── text_similarity.py     # Sentence Transformers / TF-IDF + Location + Date engine
├── templates/                 # Responsive Jinja2 HTML5 templates
├── static/
│   ├── css/style.css          # Startup-grade dark navy & indigo/purple stylesheet
│   ├── js/main.js             # Validation, image preview, weight calculator, UI helpers
│   └── uploads/               # Validated user-uploaded & demo images
└── tests/
    └── test_app.py            # End-to-end pytest suite
```

---

## 4. Installation & Running Locally

### Step 1: Create and Activate a Virtual Environment

On Windows PowerShell:
```powershell
cd lost_found_detective
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies

Dependencies are cleanly separated by environment:

- **Vercel Serverless Production (`< 10 MB` bundle)**:
  ```powershell
  python -m pip install -r requirements.txt
  ```
- **Local Development with OpenCV (`HSV + ORB`)**:
  ```powershell
  python -m pip install -r requirements-local.txt
  ```
- **Dedicated AI/ML Backend (`CLIP + SentenceTransformers` on Render/Railway/HF Spaces)**:
  ```powershell
  python -m pip install -r requirements-ml.txt
  ```
- **Automated Testing**:
  ```powershell
  python -m pip install -r requirements-dev.txt
  ```

### Step 3: Run the Application

```powershell
python app.py
```

Open your browser to: **http://127.0.0.1:5000**

### Deploying to Vercel (< 10 MB Serverless Bundle)

1. Push the updated repository (`vercel.json`, `.vercelignore`, `api/index.py`, and slim `requirements.txt`).
2. In Vercel Project Settings:
   - **Root Directory**: leave as `.` (the repository root `ReclaimX`).
   - **Python Version**: `3.12`.
   - **Environment Variables**: set `DETECTIVE_SECRET_KEY` to a random production secret.
3. Redeploy from the Vercel dashboard or `vercel --prod`.
   *(Note: Vercel `/tmp` SQLite storage is ephemeral across cold starts. For persistent multi-user production data and full PyTorch/CLIP inference, host the Flask + ML backend on Render, Railway, or Fly.io with PostgreSQL/S3 while keeping Vercel for the edge frontend or lightweight web tier.)*

---

## 5. Starter Accounts & Testing

### Built-in Evaluation Accounts (Created Automatically in SQLite)
- **Admin**: `admin@detective.local` / `Admin@123`
- **Demo User 1**: `alex@detective.local` / `Demo@123`
- **Demo User 2**: `maya@detective.local` / `Demo@123`

To quickly populate test items for demonstration:
1. Sign in as **Admin** (`admin@detective.local`).
2. Click **Admin** in the top navigation bar.
3. Click **Load Demo Test Dataset** to generate clearly labeled `[DEMO]` lost & found reports with synthetic images and run the 4-Agent AI workflow.

### Running Automated Tests
```powershell
python -m pytest tests/test_app.py -v
```

