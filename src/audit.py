import json
import os
import sqlite3
import urllib.request
from datetime import datetime

DB_PATH = os.path.join("data", "history.db")


def check_ollama_status(required_models=("llama3.2", "nomic-embed-text")):
    """Ping local Ollama directly (bypassing any system proxy) and check required models."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/tags", timeout=2) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        installed = [m.get("name", "") for m in payload.get("models", [])]
        missing = [
            req for req in required_models
            if not any(name.startswith(req) for name in installed)
        ]
        return True, missing
    except Exception:
        return False, list(required_models)


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                patient_group TEXT NOT NULL,
                diagnosis TEXT NOT NULL,
                drug TEXT NOT NULL,
                verdict TEXT NOT NULL,
                page_num INTEGER,
                explanation TEXT
            )
            """
        )


def log_verification(patient_group, diagnosis, drug, result):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO verifications
            (timestamp, patient_group, diagnosis, drug, verdict, page_num, explanation)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                patient_group,
                diagnosis,
                drug,
                result.get("verdict", ""),
                result.get("page_num"),
                result.get("explanation", ""),
            ),
        )


def get_recent_verifications(limit=10):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(
            """
            SELECT timestamp, patient_group, diagnosis, drug, verdict, page_num
            FROM verifications
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()


def build_clinical_report(patient_group, diagnosis, drug, result, xray_findings=None):
    lines = [
        "MEDRAG OFFLINE CLINICAL PRESCRIPTION VERIFICATION REPORT",
        "=" * 56,
        f"Generated At   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Patient Group  : {patient_group}",
        f"Diagnosis      : {diagnosis}",
        f"Prescription   : {drug}",
        "-" * 56,
        f"Verdict        : {result.get('verdict', 'Unknown')}",
        f"WHO AWaRe Ref  : Page {result.get('page_num', 'N/A')}",
        f"Clinical Notes : {result.get('explanation', '')}",
        f"Cited Sentence : {result.get('exact_sentence', '')}",
    ]
    if xray_findings:
        lines.append(f"X-Ray Findings : {xray_findings}")
    lines.append("=" * 56)
    return "\n".join(lines)