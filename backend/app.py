"""
app.py — Flask REST API for the AI Resume Analyzer

Endpoints:
  POST /api/analyze   — accepts resume PDF + JD text, returns full analysis
  GET  /api/health    — health check (frontend status indicator)
  GET  /              — serves the frontend index.html
"""

import os
import tempfile
from flask import Flask, request, jsonify, send_from_directory
from analyzer import extract_text_from_pdf, analyze

# ---------------------------------------------------------------------------
# Absolute paths — works no matter which directory you run the script from
# ---------------------------------------------------------------------------
# __file__ is the path to this script (backend/app.py)
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))          # .../backend
FRONTEND_DIR = os.path.join(BASE_DIR, '..', 'frontend')            # .../frontend
FRONTEND_DIR = os.path.abspath(FRONTEND_DIR)                       # resolve ..

# ---------------------------------------------------------------------------
# Flask App
# ---------------------------------------------------------------------------
app = Flask(__name__)

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin']  = '*'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    return response

# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------
@app.route('/api/health', methods=['GET', 'OPTIONS'])
def health():
    return jsonify({"status": "ok", "message": "Resume Analyzer API is running"})

# ---------------------------------------------------------------------------
# Main Analysis Endpoint
# ---------------------------------------------------------------------------
@app.route('/api/analyze', methods=['POST', 'OPTIONS'])
def analyze_resume():
    if request.method == 'OPTIONS':
        return jsonify({}), 200

    if 'resume' not in request.files:
        return jsonify({"error": "No resume file uploaded. Please attach a PDF."}), 400

    resume_file = request.files['resume']
    jd_text     = request.form.get('jd_text', '').strip()

    if resume_file.filename == '':
        return jsonify({"error": "Resume file is empty."}), 400

    if not resume_file.filename.lower().endswith('.pdf'):
        return jsonify({"error": "Only PDF files are supported."}), 400

    if len(jd_text) < 50:
        return jsonify({"error": "Job description is too short. Please paste the full JD."}), 400

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
            resume_file.save(tmp.name)
            tmp_path = tmp.name
        resume_text = extract_text_from_pdf(tmp_path)
    except Exception as e:
        return jsonify({"error": f"Failed to read PDF: {str(e)}"}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if not resume_text or len(resume_text.strip()) < 100:
        return jsonify({"error": "Could not extract enough text from the PDF. Try a text-based (non-scanned) PDF."}), 400

    try:
        result = analyze(resume_text, jd_text)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500

# ---------------------------------------------------------------------------
# Serve Frontend — uses absolute FRONTEND_DIR so path is always correct
# ---------------------------------------------------------------------------
@app.route('/')
def serve_index():
    return send_from_directory(FRONTEND_DIR, 'index.html')

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory(FRONTEND_DIR, filename)

# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"\n  Frontend : http://localhost:{port}")
    print(f"  API      : http://localhost:{port}/api/health")
    print(f"  Serving  : {FRONTEND_DIR}\n")
    app.run(host='0.0.0.0', port=port, debug=True)