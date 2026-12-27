# DeepGuard — Deployment Guide

## Overview

DeepGuard is deployed using **Railway** (recommended) or **Render** as the cloud platform,
with **Supabase PostgreSQL** as the production database (already configured).

---

## Architecture in Production

```
Users → Railway/Render (gunicorn + eventlet)
             │
        Flask + SocketIO
             │
    ┌────────┴─────────┐
    │  EnsembleDetector │  (EfficientNet-B0 × 2 + FTCN)
    │  Supabase DB      │  (cloud PostgreSQL)
    │  Google OAuth 2.0 │
    └───────────────────┘
```

---

## Option 0: Hugging Face Spaces (Recommended Free 16 GB RAM Docker Host)

DeepGuard loads TensorFlow + PyTorch + OpenCV, which needs **2+ GB RAM**. Hugging Face Spaces provides **16 GB RAM free** on Docker Spaces, and `.dockerignore` is configured to bundle only the 4 active weights (~258 MB) into the image automatically.

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) → SDK: **Docker (Blank)** → Hardware: **CPU basic (16 GB RAM, Free)**.
2. In your Space **Settings → Variables & secrets**, set:
   - `PORT=7860` (or add `app_port: 5001` to the Space `README.md` header)
   - `SECRET_KEY=<random-hex>`
   - *(Optional)* `SUPABASE_DB_URL`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`, `TURN_URL`, `TURN_USERNAME`, `TURN_CREDENTIAL`
3. Push the repo (including the 4 active weights via Git LFS or direct Docker build) to the Space remote.

---

## Option 1: Railway (2+ GB RAM Plan)

### Step 1 — Push to GitHub
```bash
git add .
git commit -m "Production deployment configuration"
git push origin master
```

### Step 2 — Deploy on Railway
1. Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub**
2. Select your `realtimedeepfake` repository
3. Railway auto-detects `Procfile` and starts deployment

### Step 3 — Set Environment Variables on Railway
In Railway dashboard → **Variables**, add:

| Variable | Value |
|---|---|
| `SECRET_KEY` | Generate: `python -c "import secrets; print(secrets.token_hex(32))"` |
| `SUPABASE_DB_URL` | Your Supabase transaction pooler URL (already in `.env`) |
| `GOOGLE_CLIENT_ID` | Your Google OAuth client ID |
| `GOOGLE_CLIENT_SECRET` | Your Google OAuth client secret |
| `GOOGLE_REDIRECT_URI` | `https://YOUR-APP.up.railway.app/auth/google/callback` |
| `USE_MYSQL` | `0` |
| `TURN_URL` | *(Optional)* `turn:your-turn-host:3478` for cross-network WebRTC |
| `TURN_USERNAME` | *(Optional)* TURN username |
| `TURN_CREDENTIAL` | *(Optional)* TURN credential/password |

### Step 4 — Update Google OAuth
1. Go to [Google Cloud Console](https://console.cloud.google.com) → APIs → Credentials
2. Edit your OAuth 2.0 Client
3. Add to **Authorized redirect URIs**: `https://YOUR-APP.up.railway.app/auth/google/callback`

### Step 5 — Upload Model Weights
Model weights are too large for git. Upload them to Railway via:
```bash
# Install Railway CLI
npm install -g @railway/cli
railway login
railway up
```

Or use Railway Volume / external storage (e.g., Supabase Storage, S3) and update `config.py` model paths.

---

## Option 2: Render

### Step 1 — Push to GitHub (same as above)

### Step 2 — Deploy on Render
1. Go to [render.com](https://render.com) → **New** → **Web Service**
2. Connect GitHub → Select repo
3. Render auto-reads `render.yaml`

### Step 3 — Set environment variables (same as Railway above)

---

## Option 3: Docker (Any Cloud — AWS, GCP, VPS)

```bash
# Build image
docker build -t deepguard .

# Run locally to test
docker run -p 5001:5001 \
  -e SECRET_KEY=your-secret \
  -e SUPABASE_DB_URL=your-url \
  -e GOOGLE_CLIENT_ID=your-id \
  -e GOOGLE_CLIENT_SECRET=your-secret \
  -e GOOGLE_REDIRECT_URI=http://localhost:5001/auth/google/callback \
  deepguard

# Push to Docker Hub
docker tag deepguard yourusername/deepguard:latest
docker push yourusername/deepguard:latest
```

---

## Model Weights — Production Strategy

Since model weights (`.keras`, `.pth`) are too large for git, use one of:

### Option A: Supabase Storage / Object Storage (Recommended)
1. Upload `advanced_attention_ffpp.keras`, `advanced_attention_v3.keras`, and `ftcn_deepfake.pth` to cloud object storage
2. Download them into `models/saved/advanced/` and `models/saved/ftcn/` on container startup

### Option B: Include in Docker Image
Remove model lines from `.dockerignore` — image will be ~500MB but self-contained:
```
# Comment these lines in .dockerignore:
# models/saved/advanced/*.keras
# models/saved/ftcn/*.pth
```

### Option C: Railway Volume
Attach a Railway Persistent Volume at `/app/models/saved/`

---

## Post-Deployment Checklist

- [ ] App loads at your Railway/Render URL
- [ ] `GET /auth/me` returns 401 (not redirect)
- [ ] Google OAuth login works with production redirect URI
- [ ] Upload a video → detection works
- [ ] Webcam analysis works
- [ ] Dashboard shows data
- [ ] Run full suite: `python -m pytest -q` (97+ passing)

---

## Local → Production Environment Diff

| Setting | Local | Production |
|---|---|---|
| Server | `python app.py` (werkzeug) | `gunicorn` + `eventlet` |
| Port | 5001 | `$PORT` (set by platform) |
| Debug | `True` | `False` (gunicorn default) |
| DB | Supabase (same) | Supabase (same) |
| OAuth redirect | `http://localhost:5001/...` | `https://your-app.up.railway.app/...` |
| Model weights | Local files | Uploaded to cloud storage |

---

## Quick Commands

```bash
# Run locally
python app.py

# Run locally with gunicorn (test production mode)
gunicorn --worker-class eventlet -w 1 --bind 0.0.0.0:5001 --timeout 120 wsgi:app

# Run all tests
python -m pytest -q
```
