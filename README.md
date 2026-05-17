
# EduWand — Adaptive MCQ Tutor (RAG + Streamlit)

EduWand is an AI-powered adaptive learning app for elementary-level math (Grades 1–6).  
It combines a curated MCQ dataset with Retrieval-Augmented Generation (RAG) and a friendly Streamlit interface to:

- Give students personalized multiple-choice quizzes with adaptive follow-up questions  
- Log every attempt into SQLite for later analysis  
- Provide teachers with a built-in dashboard to track weak topics and performance over time  

Google Colab is the recommended way to run the app, using the **`eduwand_run.ipynb` notebook as the main runner**, but you can also run it on your own machine.

---

## 1. Features

- **Adaptive MCQ engine**
  - Questions tagged by grade, topic, and difficulty (`easy / medium / hard`)
  - Follow-up questions when students struggle
  - Gamified “points” to keep learners engaged

- **RAG-based question selection**
  - JSON curriculum loaded from `data/`
  - FAISS vector index built from the questions
  - LangChain + sentence-transformers for semantic retrieval

- **Teacher view (built-in)**
  - Per-topic accuracy and weak topics
  - Timeline of attempts
  - Filterable table + CSV export

- **Lightweight backend**
  - Streamlit UI
  - SQLite database (`eduwand.db`)
  - No separate web server framework required

---

## 2. Tech Stack

- **Language:** Python 3.10+
- **UI:** Streamlit
- **Database:** SQLite (`db.py`)
- **RAG / AI:**
  - LangChain (`langchain`, `langchain-community`, `langchain-openai`, `langchain-core`, `langchain-huggingface`)
  - FAISS (`faiss-cpu`)
  - Sentence-Transformers (`sentence-transformers`, e.g. `all-MiniLM-L6-v2`)
  - Pydantic for structured outputs
- **Colab tunneling:** `pyngrok`

---

## 3. Repository Structure

From the project root (the folder that contains `app.py`):

```text
.
├── app.py                 # Main Streamlit app (student UI + Teacher mode)
├── rag_core.py            # RAG utilities: embeddings, FAISS index, LLM helpers
├── db.py                  # SQLite helpers (init DB, save answers)
├── teacher_dashboard.py   # Teacher dashboard components (used inside app.py)
├── serve_with_ngrok.py    # Helper script for running via ngrok (e.g., in Colab)
├── eduwand.db             # SQLite database (created/updated at runtime)
├── index/                 # FAISS index (index.faiss, index.pkl)
├── .eduwand_cache/        # Cache + merged JSON for index (auto-created)
├── data/                  # JSON curriculum files (per grade/topic)
│   ├── EduWand_G1_96.json
│   ├── EduWand_G2_v9-9.json
│   └── ...
└── eduwand_run.ipynb      # Main runner notebook (Google Colab / Jupyter)
```

---

## 4. Prerequisites

### For Google Colab (recommended)

- Google account
- Ngrok account (for public URL) and **ngrok auth token**
- An OpenAI-compatible Chat API (e.g. OpenAI, OpenRouter, or any service that exposes a Chat Completions compatible endpoint)

### For local / personal device

- Python **3.10+**
- `pip`
- Internet access to your chosen LLM provider (unless you use a local provider such as Ollama)
- Optional: virtual environment (recommended)

---

## 5. Quick Start on Google Colab (Recommended)

The **simplest way** to run EduWand is via the notebook **`eduwand_run.ipynb`**, which already contains:

- Dependency installation cells
- Drive mounting and `cd` into the project
- Environment variable setup
- Streamlit + ngrok launcher

### 5.1. Using `eduwand_run.ipynb` (preferred)

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `eduwand_run.ipynb` or open it from your Google Drive.
3. Make sure the project folder (containing `app.py`, `rag_core.py`, `data/`, etc.) is available in the Colab filesystem (usually via Drive).
4. Run the cells **top to bottom**:
   - First cells: install Python packages.
   - Middle cells: mount Google Drive and `cd` into your project folder.
   - Config cell: set environment variables (`OPENAI_API_KEY`, model name, ngrok token).
   - Final cell: starts the Streamlit app and prints a public URL.

When the final cell runs, Colab will display a URL (via ngrok) such as:

```text
✅ Public URL: https://xxxxxxxx.ngrok.io
```

Click that URL to open the EduWand web app.

> You usually only need to edit the **configuration cell** (API key, model name, and ngrok token); the rest of the cells can remain as they are.

### 5.2. (Optional) Manual setup in a fresh notebook

If you prefer to create your own notebook instead of using `eduwand_run.ipynb`, you can follow these steps.

#### Install dependencies

In a **code cell**:

```python
!pip install -U   streamlit pyngrok   langchain langchain-community langchain-core langchain-openai langchain-huggingface   sentence-transformers faiss-cpu   pandas pydantic
```

#### Mount Google Drive and move into the project

```python
from google.colab import drive
drive.mount('/content/drive')

# Adjust this path to where your project lives in Drive
%cd /content/drive/MyDrive/eduwand-project/eduwand
```

#### Configure LLM & environment variables

In a new cell:

```python
import os

# Which backend to use: "openai" (ChatOpenAI) or "ollama" (ChatOllama)
os.environ["LLM_PROVIDER"] = "openai"

# Chat model used by rag_core; adjust to any available chat model ID
os.environ["LLM_MODEL"] = "gpt-4o-mini"   # or another compatible model

# API key & base URL (OpenAI-compatible)
os.environ["OPENAI_API_KEY"]  = "YOUR_API_KEY_HERE"
# Only needed if you're using a non-default base (e.g., OpenRouter or self-hosted)
# os.environ["OPENAI_API_BASE"] = "https://your-provider/api/v1"
# os.environ["OPENAI_BASE_URL"] = "https://your-provider/api/v1"

# Optional EduWand settings (usually safe to skip)
# os.environ["EDUWAND_DATASET"]    = "data/*.json"
# os.environ["EDUWAND_CACHE_DIR"] = ".eduwand_cache"
# os.environ["EDUWAND_INDEX_DIR"] = "index"
# os.environ["EDUWAND_TOPK"]      = "12"
```

> ⚠️ Never commit your real API key or ngrok token into the repository.  
> Keep them only in your Colab notebook or environment variables.

#### Configure ngrok and launch the app

```python
import os
!pip -q install streamlit pyngrok

# Set your ngrok auth token
os.environ["NGROK_AUTH_TOKEN"] = "YOUR_NGROK_TOKEN_HERE"

# Start Streamlit via serve_with_ngrok.py
!python serve_with_ngrok.py
```

The notebook will print a line like:

```text
✅ Public URL: https://xxxxxxxx.ngrok.io
```

Click that URL to open the EduWand web app.

- Choose **Student** mode for the quiz.
- Choose **Teacher** mode on the sidebar and use the default teacher password (see below) to access analytics.

---

## 6. Running Locally on Your Own Device

### 6.1. Clone or download the project

```bash
# Using git (preferred)
git clone <your-repo-url>.git
cd eduwand  # or the folder that contains app.py

# Or download the zip and extract, then cd into that folder
```

### 6.2. Create and activate a virtual environment (optional but recommended)

```bash
python -m venv .venv
# On macOS/Linux:
source .venv/bin/activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

### 6.3. Install dependencies

```bash
pip install   streamlit   langchain langchain-community langchain-core langchain-openai langchain-huggingface   sentence-transformers faiss-cpu   pandas pydantic
```

(`pyngrok` is only needed if you want a public tunnel like in Colab.)

### 6.4. Configure environment variables

On **macOS / Linux** (bash/zsh):

```bash
export LLM_PROVIDER="openai"
export LLM_MODEL="gpt-4o-mini"
export OPENAI_API_KEY="YOUR_API_KEY_HERE"
# export OPENAI_API_BASE="https://your-provider/api/v1"  # if non-default
# export OPENAI_BASE_URL="https://your-provider/api/v1"
```

On **Windows PowerShell**:

```powershell
$env:LLM_PROVIDER="openai"
$env:LLM_MODEL="gpt-4o-mini"
$env:OPENAI_API_KEY="YOUR_API_KEY_HERE"
# $env:OPENAI_API_BASE="https://your-provider/api/v1"
# $env:OPENAI_BASE_URL="https://your-provider/api/v1"
```

Optional overrides (usually not required):

- `EDUWAND_DATASET` — comma-separated file patterns, e.g. `data/*.json,extra/*.json`
- `EDUWAND_CACHE_DIR` — where to store the merged JSON cache (default: `.eduwand_cache`)
- `EDUWAND_INDEX_DIR` — directory for FAISS index (default: same as cache dir)
- `EDUWAND_TOPK` — how many candidates RAG retrieves before filtering (default: `12`)

### 6.5. Run the app

From the project root (where `app.py` lives):

```bash
streamlit run app.py
```

Streamlit will print a local URL, typically:

```text
  Local URL: http://localhost:8501
```

Open that URL in your browser.

- **Student mode:** take adaptive quizzes.
- **Teacher mode:** select `Teacher` in the sidebar and enter the password below.

---

## 7. Using the Teacher Dashboard

The teacher dashboard is embedded in the main app:

1. Open the app (Colab public URL or `http://localhost:8501`).
2. In the sidebar, choose **Teacher** mode.
3. Enter the current password:

```text
eduwand123
```

> ⚠️ For any real deployment, change this password in `app.py`  
> (search for `teacher_password` or the string `"eduwand123"`).

The dashboard lets you:

- See **accuracy by topic** and grade
- Identify **weak topics** (low accuracy)
- Explore **individual attempts**
- Download filtered attempts as CSV
- View **session-level** histories

All of this is powered by the SQLite file `eduwand.db` created in the project directory.

---

## 8. Data Format (MCQ JSON)

The app expects each JSON file under `data/` to be either:

```json
[
  { ... question objects ... }
]
```

or:

```json
{
  "questions": [
    { ... question objects ... }
  ]
}
```

Each question object typically includes:

- `question_id` (string)
- `grade` (integer)
- `topic` (string)
- `level` (`"easy" | "medium" | "hard"` — normalized by `rag_core.normalize_level`)
- `stem` (question text)
- `options` (dict like `{ "A": "...", "B": "...", "C": "...", "D": "..." }` or a list of options)
- `answer` (e.g. `"A"`)
- Optional: `explanation`, `teacher_tip`, `skills`, `bloom`, `follow_up_questions`, `final_teacher_message`

You can add or modify JSON files in `data/` and the app will pick them up automatically.

---

## 9. Troubleshooting

- **“RAG index: disabled or unavailable” in sidebar**
  - Make sure these packages are installed:  
    `langchain`, `langchain-community`, `langchain-core`, `langchain-openai`, `langchain-huggingface`, `sentence-transformers`, `faiss-cpu`
  - Check that there are valid JSON files under `data/`
  - Verify that `EDUWAND_DATASET` (if set) points to real files

- **FAISS or embedding import errors**
  - Reinstall:  
    `pip install --upgrade faiss-cpu sentence-transformers langchain-huggingface`
  - On some Windows setups, using Conda can make FAISS installation easier.

- **No questions appearing**
  - Confirm JSON format (list or `{ "questions": [...] }`)
  - Ensure each question has at least `grade`, `topic`, `stem`, `options`, and `answer`.

- **Database not updating**
  - Check that the app can write to `eduwand.db` (file permissions).
  - Delete `eduwand.db` if you want a fresh start; it will be recreated.

---

## 10. License & Attribution

This project is intended for educational and demo purposes (e.g., as part of a Generative AI / LLM bootcamp).  
