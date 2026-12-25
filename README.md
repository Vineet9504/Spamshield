# SpamShield

SpamShield is a machine-learning SMS and email spam/phishing detection application with a FastAPI backend, a React + Vite web UI, and an optional Electron Windows desktop build.

## Project Structure

- `backend.py` — FastAPI prediction API (`/api/health`, `/api/predict`) combining a Linear SVM SMS classifier, a smishing classifier, an email classifier, and heuristic risk/context checks.
- `auth.py` — User authentication and security-question password recovery (`/api/auth/*`) backed by SQLite (`users.db`).
- `admin.py` & `create_admin.py` — Admin dashboard API (`/api/admin/*`) and CLI helper for creating an admin account in `admin.db`.
- `frontend/` — React + Vite web application and Electron desktop wrapper (`frontend/desktop/main.cjs`).
- `dataset/` — SMS corpora and evaluation holdout sets (`df.csv` for retraining the email model is excluded from git due to GitHub's 100 MB limit).
- `*.pkl` — Pre-trained scikit-learn pipelines (`sms_svm_model.pkl`, `sms_smishing_model.pkl`, `email_spam_model.pkl`).
- `train_svm_sms_model.py`, `train_smishing_model.py`, `train_email_model.py`, `evaluate_sms_model.py` — Model training and evaluation scripts (see [`MODEL_EVALUATION.md`](MODEL_EVALUATION.md)).

## Setup & Running Locally

### 1. Environment Variables

Copy `.env.example` to `.env` and set a strong `SPAMSHIELD_SECRET_KEY`:

```powershell
Copy-Item .env.example .env
```

### 2. Backend (FastAPI)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend:app --reload --host 127.0.0.1 --port 8000
```

Optional — create an administrator account:

```powershell
python create_admin.py
```

### 3. Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite dev URL (typically `http://localhost:5173`).

## Model Training & Evaluation

See [`MODEL_EVALUATION.md`](MODEL_EVALUATION.md) for the template-isolated SMS evaluation workflow:

```powershell
python build_sms_evaluation_sets.py
python train_svm_sms_model.py
python evaluate_sms_model.py
```

To retrain the email classifier (`train_email_model.py`), place your labeled `df.csv` (`label`, `text` columns) in `dataset/df.csv` (ignored by git due to file size).

## Windows Desktop Installer

See [`desktop_installer_README.md`](desktop_installer_README.md) for PyInstaller + Electron NSIS packaging instructions.
