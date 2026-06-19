"""
analyzer.py — Core NLP engine for the AI Resume Analyzer

What this file does (and why each piece exists):
  1. PDF text extraction     — reads raw text from uploaded resume PDFs
  2. Skill extraction        — finds known tech skills in any text
  3. TF-IDF + cosine sim     — baseline keyword-based match score
  4. Sentence Transformers   — semantic similarity (understands meaning, not just keywords)
  5. Scoring engine          — weighted ATS score out of 100
  6. Gap analysis            — which JD skills are missing from resume
"""

import re
import string
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# SKILL DICTIONARY
# A flat list of skills we scan for.  Extend this freely.
# ---------------------------------------------------------------------------
SKILLS = [
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "ruby", "swift", "kotlin", "scala", "r", "matlab", "php", "bash", "shell",
    # Web / Frontend
    "react", "vue", "angular", "nextjs", "html", "css", "tailwind", "sass",
    "webpack", "vite", "redux",
    # Backend / APIs
    "node.js", "nodejs", "express", "fastapi", "flask", "django", "spring",
    "graphql", "rest", "grpc",
    # Data / ML
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras",
    "xgboost", "lightgbm", "matplotlib", "seaborn", "nltk", "spacy",
    "huggingface", "transformers", "langchain", "openai",
    # Databases
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    "cassandra", "dynamodb", "sqlite", "oracle",
    # DevOps / Cloud
    "docker", "kubernetes", "aws", "gcp", "azure", "terraform", "ansible",
    "jenkins", "github actions", "ci/cd", "linux", "nginx",
    # Tools / Practices
    "git", "github", "jira", "agile", "scrum", "microservices",
    "distributed systems", "websockets", "message queue", "kafka",
    "system design", "data structures", "algorithms",
]


# ---------------------------------------------------------------------------
# 1. PDF EXTRACTION
# ---------------------------------------------------------------------------
def extract_text_from_pdf(file_path: str) -> str:
    """
    Opens a PDF and returns all its text as one string.
    pdfplumber handles multi-column layouts better than PyPDF2.
    """
    text_parts = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


# ---------------------------------------------------------------------------
# 2. TEXT CLEANING
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Lowercases and removes punctuation/extra whitespace.
    TF-IDF works on tokens — clean text gives cleaner token counts.
    """
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)   # replace punctuation with spaces
    text = re.sub(r'\s+', ' ', text)        # collapse multiple spaces
    return text.strip()


# ---------------------------------------------------------------------------
# 3. SKILL EXTRACTION
# ---------------------------------------------------------------------------
def extract_skills(text: str) -> list:
    """
    Scans cleaned text for any skill from our SKILLS list.
    Returns a deduplicated, sorted list of found skills.
    Why: recruiters and ATS systems both look for exact skill keywords.
    """
    cleaned = clean_text(text)
    found = []
    for skill in SKILLS:
        # Use word-boundary-aware matching so "r" doesn't match inside "react"
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, cleaned):
            found.append(skill)
    return sorted(set(found))


# ---------------------------------------------------------------------------
# 4. TF-IDF COSINE SIMILARITY
# ---------------------------------------------------------------------------
def tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """
    TF-IDF converts each document into a vector of weighted word counts.
    Cosine similarity measures the angle between those two vectors.
    Result: 0.0 (nothing in common) → 1.0 (identical).

    Why TF-IDF and not just word count?
      - TF (term frequency): words used more often in the doc score higher
      - IDF (inverse document frequency): common words like "the" are penalised
      Together they surface the words that are actually important.
    """
    vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
    # Fit on both documents so the vocabulary covers both
    tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(float(score) * 100, 1)   # return as 0–100 percentage


# ---------------------------------------------------------------------------
# 5. SENTENCE TRANSFORMER SIMILARITY  (semantic, not just keyword)
# ---------------------------------------------------------------------------

# Load the model ONCE at import time so it isn't reloaded on every request.
# This matters a lot in production — loading the model takes ~2 seconds.
# _ST_MODEL is None if sentence-transformers isn't installed; the function
# falls back to TF-IDF in that case.
_ST_MODEL = None
_ST_UTIL   = None
try:
    from sentence_transformers import SentenceTransformer, util as _st_util
    _ST_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
    _ST_UTIL  = _st_util
    print("✅ Sentence Transformers loaded (semantic similarity active)")
except Exception:
    print("⚠️  sentence-transformers not found — using TF-IDF fallback")


def semantic_similarity(resume_text: str, jd_text: str) -> float:
    """
    Uses a pre-trained sentence embedding model (all-MiniLM-L6-v2).
    Each document becomes a 384-dimensional vector capturing MEANING.
    'Python Developer' and 'Software Engineer using Python' will score high
    even though they share few exact words — TF-IDF misses this.
    Falls back gracefully to TF-IDF if the model isn't available.
    """
    if _ST_MODEL is None:
        return tfidf_similarity(resume_text, jd_text)
    try:
        r_trunc = resume_text[:3000]   # truncate to avoid memory spikes
        j_trunc = jd_text[:3000]
        emb_r = _ST_MODEL.encode(r_trunc, convert_to_tensor=True)
        emb_j = _ST_MODEL.encode(j_trunc, convert_to_tensor=True)
        score = _ST_UTIL.cos_sim(emb_r, emb_j).item()
        return round(float(score) * 100, 1)
    except Exception:
        return tfidf_similarity(resume_text, jd_text)


# ---------------------------------------------------------------------------
# 6. SCORING ENGINE
# ---------------------------------------------------------------------------
def compute_ats_score(
    similarity: float,
    resume_skills: list,
    jd_skills: list,
    resume_text: str,
    jd_text: str,
) -> dict:
    """
    Weighted ATS score out of 100.

    Weights:
      40% — semantic similarity (overall language match)
      30% — skill overlap (matched skills / total JD skills)
      20% — keyword coverage (how many JD words appear in resume)
      10% — length/detail bonus (longer resumes tend to have more info)

    Returns a dict with the total score and each component for transparency.
    """
    # --- Component 1: similarity (0–100) → scaled to 40 pts ---
    sim_score = (similarity / 100) * 40

    # --- Component 2: skill overlap (0–100) → scaled to 30 pts ---
    if jd_skills:
        matched = set(resume_skills) & set(jd_skills)
        skill_pct = len(matched) / len(jd_skills)
    else:
        skill_pct = 0.5   # no skills in JD — neutral
    skill_score = skill_pct * 30

    # --- Component 3: keyword coverage → scaled to 20 pts ---
    jd_words = set(clean_text(jd_text).split())
    resume_words = set(clean_text(resume_text).split())
    # Ignore very short words (< 4 chars) — they're usually noise
    meaningful_jd_words = {w for w in jd_words if len(w) >= 4}
    if meaningful_jd_words:
        keyword_pct = len(meaningful_jd_words & resume_words) / len(meaningful_jd_words)
    else:
        keyword_pct = 0.5
    keyword_score = keyword_pct * 20

    # --- Component 4: length/detail bonus → scaled to 10 pts ---
    word_count = len(resume_text.split())
    # 300 words ≈ minimum acceptable resume; 700+ = well-detailed
    length_pct = min(word_count / 700, 1.0)
    length_score = length_pct * 10

    total = sim_score + skill_score + keyword_score + length_score

    return {
        "total": round(total),
        "breakdown": {
            "semantic_similarity": round(sim_score, 1),
            "skill_match": round(skill_score, 1),
            "keyword_coverage": round(keyword_score, 1),
            "detail_score": round(length_score, 1),
        }
    }


# ---------------------------------------------------------------------------
# 7. GAP ANALYSIS + SUGGESTIONS
# ---------------------------------------------------------------------------
def get_missing_skills(resume_skills: list, jd_skills: list) -> list:
    """Skills required by JD but absent from the resume."""
    return sorted(set(jd_skills) - set(resume_skills))


def generate_suggestions(missing_skills: list, ats_score: int, similarity: float) -> list:
    """
    Simple rule-based suggestions — gives the user actionable next steps.
    In a more advanced version this could call an LLM.
    """
    suggestions = []

    if ats_score < 50:
        suggestions.append("Your resume has low overall alignment with this JD. Consider rewriting your summary to mirror the job description language.")
    elif ats_score < 70:
        suggestions.append("Good foundation — tailor your bullet points to include more JD-specific terminology.")
    else:
        suggestions.append("Strong match! Minor tweaks to keywords could push this above 85.")

    if missing_skills:
        top_missing = missing_skills[:5]
        suggestions.append(f"Add these missing skills to your resume (if you have them): {', '.join(top_missing)}.")

    if similarity < 40:
        suggestions.append("Low semantic similarity — the overall tone/language of your resume doesn't mirror the JD. Try to use similar phrasing for your experience descriptions.")

    suggestions.append("Quantify achievements where possible — e.g. 'Reduced latency by 40%' outperforms 'Improved performance'.")
    suggestions.append("Ensure your resume is in plain text format for ATS parsing — avoid tables, text boxes, and columns.")

    return suggestions


# ---------------------------------------------------------------------------
# 8. MASTER ANALYSIS FUNCTION
# ---------------------------------------------------------------------------
def analyze(resume_text: str, jd_text: str) -> dict:
    """
    Full pipeline:
      resume text + JD text → complete analysis dict

    Called by the Flask API. Returns everything the frontend needs.
    """
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)
    missing_skills = get_missing_skills(resume_skills, jd_skills)
    matched_skills = sorted(set(resume_skills) & set(jd_skills))

    # Try semantic similarity first (better), falls back to TF-IDF
    similarity = semantic_similarity(resume_text, jd_text)
    # Also compute TF-IDF score so we can show both
    tfidf_score = tfidf_similarity(resume_text, jd_text)

    ats = compute_ats_score(similarity, resume_skills, jd_skills, resume_text, jd_text)
    suggestions = generate_suggestions(missing_skills, ats["total"], similarity)

    return {
        "ats_score": ats["total"],
        "score_breakdown": ats["breakdown"],
        "semantic_similarity": similarity,
        "tfidf_similarity": tfidf_score,
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "suggestions": suggestions,
        "resume_word_count": len(resume_text.split()),
        "jd_word_count": len(jd_text.split()),
    }