# AI Resume Analyzer

An AI-powered resume analysis tool that compares your resume against a job description using NLP and Sentence Transformers. Built with Python, Flask, and vanilla HTML/JS.

## What it does

Upload your resume PDF + paste a job description → get:

- **ATS Score /100** — weighted compatibility score
- **Semantic Similarity** — meaning-aware match via Sentence Transformers (`all-MiniLM-L6-v2`)
- **TF-IDF Similarity** — keyword-based match for comparison
- **Skill gap analysis** — which skills the JD needs that your resume is missing
- **Actionable suggestions** — specific things to fix

---

## Tech stack & why each piece exists

| Layer | Tool | Why |
|---|---|---|
| PDF parsing | `pdfplumber` | Better multi-column handling than PyPDF2 |
| Keyword similarity | `scikit-learn` TF-IDF + cosine sim | Fast, no model download needed |
| Semantic similarity | `sentence-transformers` `all-MiniLM-L6-v2` | Understands meaning, not just keywords |
| Backend / API | `Flask` | Lightweight, minimal boilerplate |
| Frontend | Vanilla HTML/CSS/JS | Zero build tools needed |

---

## Concepts you're learning

### TF-IDF (Term Frequency–Inverse Document Frequency)
- **TF**: how often a word appears in this document
- **IDF**: penalises words that appear in every document (like "the")
- Together: surfaces the words that matter *specifically* in this document

### Cosine Similarity
- Converts each document to a vector of TF-IDF weights
- Measures the angle between the two vectors
- 0.0 = nothing in common, 1.0 = identical

### Sentence Embeddings
- A sentence transformer converts a sentence to 384 numbers (a vector)
- "Python Developer" and "Software Engineer using Python" end up close in vector space
- TF-IDF would give these a low score; embeddings give a high score

### Scoring Engine (weighted, 100 pts total)
```
40 pts — Semantic similarity
30 pts — Skill overlap (resume skills ∩ JD skills)
20 pts — Keyword coverage (JD words found in resume)
10 pts — Resume detail/length bonus
```

---

## Project structure

```
resume_analyzer/
├── backend/
│   ├── analyzer.py     ← core NLP logic (TF-IDF, embeddings, scoring)
│   └── app.py          ← Flask API server
├── frontend/
│   └── index.html      ← single-file frontend (upload UI + results dashboard)
├── requirements.txt
└── README.md
```

---

## Setup & Run

### 1. Clone / download the project

```bash
cd resume_analyzer
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

`sentence-transformers` is optional — the app gracefully falls back to TF-IDF if it's not installed.

### 3. Run the server

```bash
cd backend
python app.py
```

Open **http://localhost:5000** in your browser.

The Flask server serves both the API (`/api/analyze`) and the frontend (`/`).

---

## API reference

### `POST /api/analyze`

**Request** (multipart/form-data):
| Field | Type | Description |
|---|---|---|
| `resume` | file | PDF resume |
| `jd_text` | string | Full job description text |

**Response** (JSON):
```json
{
  "ats_score": 72,
  "score_breakdown": {
    "semantic_similarity": 28.4,
    "skill_match": 21.0,
    "keyword_coverage": 16.2,
    "detail_score": 8.0
  },
  "semantic_similarity": 71.0,
  "tfidf_similarity": 48.3,
  "resume_skills": ["python", "docker", "redis"],
  "jd_skills": ["python", "docker", "redis", "aws", "kubernetes"],
  "matched_skills": ["python", "docker", "redis"],
  "missing_skills": ["aws", "kubernetes"],
  "suggestions": ["..."],
  "resume_word_count": 420,
  "jd_word_count": 310
}
```

### `GET /api/health`

Returns `{ "status": "ok" }` — used by frontend status indicator.

---

## Deployment

### Backend → Render

1. Push your project to GitHub
2. Go to [render.com](https://render.com) → New Web Service
3. Build command: `pip install -r requirements.txt`
4. Start command: `cd backend && gunicorn app:app`
5. Set environment variable: `PORT=10000`

```bash
# Add gunicorn to requirements.txt for production:
pip install gunicorn
```

### Frontend → Vercel / Netlify

Just drag the `frontend/` folder into Netlify drop zone, or:
```bash
# Update API_BASE in index.html to your Render URL:
const API_BASE = 'https://your-app.onrender.com';
```

---

## Resume bullet point (for your resume after completing this)

> Built an AI-powered Resume Analyzer using Python, Flask, NLP (TF-IDF, cosine similarity), and Sentence Transformers to evaluate resume-job description compatibility, identify skill gaps, and generate ATS-focused recommendations.

---

## Extending the project

Ideas to level up after the MVP:

- **Level 2**: Replace the hardcoded skills list with spaCy NER (named entity recognition)
- **Level 3**: Add an LLM call (OpenAI / Claude API) to generate richer suggestions
- **Level 4**: Vector database (FAISS) to match resume against multiple JDs at once
- **Level 5**: Add a PostgreSQL database to store analysis history per user