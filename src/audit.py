import os
import csv
import io
import json
import sqlite3
import urllib.request
from datetime import datetime
from pathlib import Path
from fpdf import FPDF

DB_PATH = Path("data/history.db")
OLLAMA_TAGS_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/tags"
REQUIRED_MODELS = ["llama3.2", "nomic-embed-text"]


def _pdf_safe(text):
    if text is None:
        return ""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2265": ">=",
        "\u2264": "<=",
        "\u00b7": "|",
    }
    s = str(text)
    for bad, good in replacements.items():
        s = s.replace(bad, good)
    return s.encode("latin-1", "replace").decode("latin-1")


def check_ollama_status(required_models=REQUIRED_MODELS, timeout=3):
    try:
        with urllib.request.urlopen(OLLAMA_TAGS_URL, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        installed = [m.get("name", "").lower() for m in payload.get("models", [])]
        missing = []
        for req in required_models:
            req_l = req.lower()
            if not any(name == req_l or name.startswith(f"{req_l}:") for name in installed):
                missing.append(req)
        return True, missing
    except Exception:
        return False, list(required_models)


def _get_connection(db_path=DB_PATH):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS verifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            patient_group TEXT NOT NULL,
            diagnosis TEXT NOT NULL,
            prescribed_drug TEXT NOT NULL,
            verdict TEXT NOT NULL,
            page_num INTEGER NOT NULL,
            allergies TEXT DEFAULT '',
            weight_kg REAL,
            weight_band TEXT DEFAULT '',
            guardrail_triggered TEXT DEFAULT '',
            explanation TEXT DEFAULT ''
        )
        """
    )

    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(verifications)").fetchall()
    }
    migrations = {
        "allergies": "TEXT DEFAULT ''",
        "weight_kg": "REAL",
        "weight_band": "TEXT DEFAULT ''",
        "guardrail_triggered": "TEXT DEFAULT ''",
        "explanation": "TEXT DEFAULT ''",
    }
    for col, col_def in migrations.items():
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE verifications ADD COLUMN {col} {col_def}")

    conn.commit()
    return conn


def log_verification(
    patient_group,
    diagnosis,
    prescribed_drug,
    result,
    allergies="",
    weight_kg=None,
    db_path=DB_PATH,
):
    conn = _get_connection(db_path)
    try:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """
            INSERT INTO verifications (
                timestamp, patient_group, diagnosis, prescribed_drug,
                verdict, page_num, allergies, weight_kg, weight_band,
                guardrail_triggered, explanation
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                str(patient_group),
                str(diagnosis),
                str(prescribed_drug),
                str(result.get("verdict", "Caution")),
                int(result.get("page_num", 1)),
                str(allergies or ""),
                float(weight_kg) if weight_kg is not None else None,
                str(result.get("weight_band") or ""),
                str(result.get("guardrail_triggered") or ""),
                str(result.get("explanation") or ""),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_recent_verifications(limit=5, db_path=DB_PATH):
    conn = _get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT timestamp, patient_group, diagnosis, prescribed_drug, verdict, page_num
            FROM verifications
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return rows
    finally:
        conn.close()


def export_verifications_csv(db_path=DB_PATH):
    conn = _get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                id, timestamp, patient_group, weight_kg, weight_band,
                allergies, diagnosis, prescribed_drug, verdict,
                guardrail_triggered, page_num, explanation
            FROM verifications
            ORDER BY id DESC
            """
        ).fetchall()
    finally:
        conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "ID",
            "Timestamp",
            "Patient Group",
            "Weight (kg)",
            "WHO Weight Band",
            "Known Allergies",
            "Diagnosis",
            "Prescribed Medicine",
            "Verdict",
            "Guardrail Triggered",
            "Cited WHO Page",
            "Clinical Explanation",
        ]
    )
    writer.writerows(rows)
    return output.getvalue()


def build_clinical_report(
    patient_group,
    diagnosis,
    prescribed_drug,
    result,
    xray_findings=None,
    allergies="",
    weight_kg=None,
):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "================================================================",
        "MedRAG - Offline Clinical Prescription Verification Report",
        "================================================================",
        f"Generated At       : {ts}",
        f"Patient Group      : {patient_group}",
    ]
    if weight_kg is not None and result.get("weight_band"):
        lines.append(
            f"Pediatric Weight   : {float(weight_kg):g} kg (WHO Band: {result['weight_band']})"
        )
    lines.append(f"Known Allergies    : {allergies.strip() if allergies else 'None reported'}")
    lines.append(f"Diagnosis          : {diagnosis}")
    lines.append(f"Prescribed Drug    : {prescribed_drug}")
    if xray_findings:
        lines.append(f"Chest X-Ray Vision : {xray_findings}")
    lines.extend(
        [
            "----------------------------------------------------------------",
            f"Clinical Verdict   : {result.get('verdict', 'Caution')}",
            f"Safety Guardrail   : {result.get('guardrail_triggered') or 'None'}",
            f"Cited WHO Page     : Page {result.get('page_num', 1)}",
            f"Highlight Target   : {result.get('exact_sentence', '')}",
            "----------------------------------------------------------------",
            "WHO Clinical Reasoning:",
            str(result.get("explanation", "")).strip(),
            "----------------------------------------------------------------",
            "Disclaimer: Offline clinical decision-support aid grounded in",
            "WHO AWaRe guidelines. Final prescribing decisions remain the",
            "responsibility of a licensed clinician.",
            "================================================================",
        ]
    )
    return "\n".join(lines) + "\n"


def build_clinical_pdf(
    patient_group,
    diagnosis,
    prescribed_drug,
    result,
    highlighted_img_path=None,
    xray_findings=None,
    allergies="",
    weight_kg=None,
):
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Header banner
    pdf.set_fill_color(23, 48, 87)
    pdf.rect(0, 0, 210, 30, style="F")
    pdf.set_xy(12, 8)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, "MedRAG - Offline Clinical Verification Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(12)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(210, 227, 245)
    pdf.cell(
        0,
        6,
        _pdf_safe(f"100% Local Execution | WHO AWaRe Guidelines | Generated: {ts}"),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    # Color-coded Verdict Box
    verdict = str(result.get("verdict", "Caution")).strip()
    v_lower = verdict.lower()
    if v_lower == "safe":
        fill_rgb, border_rgb, text_rgb = (227, 247, 232), (33, 140, 69), (23, 107, 51)
    elif v_lower == "mismatch":
        fill_rgb, border_rgb, text_rgb = (252, 230, 230), (199, 41, 41), (166, 28, 28)
    else:
        fill_rgb, border_rgb, text_rgb = (255, 245, 219), (204, 133, 13), (148, 94, 5)

    pdf.set_y(36)
    pdf.set_fill_color(*fill_rgb)
    pdf.set_draw_color(*border_rgb)
    pdf.set_text_color(*text_rgb)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(
        0,
        13,
        _pdf_safe(f"  CLINICAL VERDICT: {verdict.upper()}"),
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )

    # Deterministic Guardrail Alert Banner (if triggered)
    guardrail = result.get("guardrail_triggered")
    if guardrail:
        guardrail_labels = {
            "allergy_contraindication": "DETERMINISTIC SAFETY GUARDRAIL: ALLERGY CONTRAINDICATION",
            "watch_reserve_misuse": "DETERMINISTIC SAFETY GUARDRAIL: WHO WATCH/RESERVE STEWARDSHIP ALERT",
            "viral_infection": "DETERMINISTIC SAFETY GUARDRAIL: VIRAL INFECTION (NO ANTIBIOTICS)",
        }
        banner_text = guardrail_labels.get(guardrail, f"SAFETY GUARDRAIL: {guardrail.upper()}")
        pdf.ln(3)
        pdf.set_fill_color(250, 235, 235)
        pdf.set_draw_color(199, 41, 41)
        pdf.set_text_color(166, 28, 28)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(
            0,
            9,
            _pdf_safe(f"  {banner_text}"),
            border=1,
            fill=True,
            new_x="LMARGIN",
            new_y="NEXT",
        )

    # Patient & Prescription Details
    pdf.ln(6)
    pdf.set_text_color(25, 51, 89)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "Patient & Prescription Details", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(191, 204, 219)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    patient_display = str(patient_group)
    if weight_kg is not None and result.get("weight_band"):
        patient_display += f" ({float(weight_kg):g} kg - WHO Band: {result['weight_band']})"

    fields = [
        ("Patient Group", patient_display),
        ("Known Allergies", allergies.strip() if allergies else "None reported"),
        ("Diagnosis", diagnosis),
        ("Prescribed Medicine", prescribed_drug),
        ("Cited WHO Page", f"WHO AWaRe Antibiotic Book - Page {result.get('page_num', 1)}"),
        ("Highlight Target", f'"{result.get("exact_sentence", "")}"'),
    ]
    if xray_findings:
        fields.append(("Chest X-Ray Vision", xray_findings))

    for label, value in fields:
        pdf.set_x(10)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(51, 51, 51)
        pdf.cell(45, 7, _pdf_safe(f"{label}:"))
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(145, 7, _pdf_safe(value), new_x="LMARGIN", new_y="NEXT")

    # WHO Clinical Reasoning
    pdf.ln(4)
    pdf.set_text_color(25, 51, 89)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 7, "WHO AWaRe Clinical Reasoning", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(191, 204, 219)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(3)

    pdf.set_fill_color(247, 250, 252)
    pdf.set_draw_color(209, 219, 230)
    pdf.set_text_color(26, 26, 26)
    pdf.set_font("Helvetica", "", 10.5)
    pdf.multi_cell(
        0,
        6.5,
        _pdf_safe(str(result.get("explanation", "")).strip()),
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )

    # Footer Disclaimer
    pdf.ln(8)
    pdf.set_text_color(107, 115, 122)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.multi_cell(
        0,
        5,
        "Disclaimer: MedRAG is an offline clinical decision-support tool grounded in WHO AWaRe guidance. "
        "It does not replace clinical judgment; final prescribing decisions remain the responsibility of a licensed clinician.",
    )

    # Page 2: Embedded Highlighted WHO Evidence Page
    if highlighted_img_path and Path(highlighted_img_path).exists():
        pdf.add_page()
        pdf.set_fill_color(23, 48, 87)
        pdf.rect(0, 0, 210, 20, style="F")
        pdf.set_xy(12, 6)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(
            0,
            8,
            _pdf_safe(f"WHO AWaRe Textbook Evidence - Page {result.get('page_num', 1)}"),
        )
        pdf.image(str(highlighted_img_path), x=20, y=25, w=170)

    return bytes(pdf.output())
