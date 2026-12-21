import csv
import io
from PIL import Image
from src.audit import (
    build_clinical_pdf,
    build_clinical_report,
    export_verifications_csv,
    get_recent_verifications,
    log_verification,
)
from src.rag_engine import (
    check_allergy_contraindication,
    check_watch_reserve_misuse,
    cosine_search,
    get_who_weight_band,
)


# --- 1. Pediatric WHO Weight-Band Mapping ---
def test_who_weight_bands():
    assert get_who_weight_band(2.5) == "<3 kg"
    assert get_who_weight_band(5.0) == "3-<6 kg"
    assert get_who_weight_band(8.5) == "6-<10 kg"
    assert get_who_weight_band(12.0) == "10-<15 kg"
    assert get_who_weight_band(17.0) == "15-<20 kg"
    assert get_who_weight_band(25.0) == "20-<30 kg"
    assert get_who_weight_band(35.0) == ">=30 kg (adult-equivalent band)"
    assert get_who_weight_band(None) is None
    assert get_who_weight_band(-5) is None


# --- 2. Deterministic Allergy Guardrail ---
def test_allergy_class_contraindications():
    hit_pen = check_allergy_contraindication("Amoxicillin 500mg q8h", "Penicillin")
    assert hit_pen is not None
    assert hit_pen["matched_class"] == "penicillin"
    assert hit_pen["matched_drug"] == "amoxicillin"

    hit_beta = check_allergy_contraindication("Cefalexin 500mg q8h", "Beta-lactam")
    assert hit_beta is not None
    assert hit_beta["matched_class"] == "beta-lactam"

    hit_sulfa = check_allergy_contraindication("Co-trimoxazole 160/800mg", "Sulfa allergy")
    assert hit_sulfa is not None
    assert hit_sulfa["matched_class"] == "sulfa"


def test_allergy_direct_match_and_safe_cases():
    hit_direct = check_allergy_contraindication("Amoxicillin 500mg q12h", "Amoxicillin")
    assert hit_direct is not None
    assert hit_direct["matched_class"] == "direct match"

    assert check_allergy_contraindication("Azithromycin 500mg OD", "Penicillin") is None
    assert check_allergy_contraindication("Amoxicillin 500mg q8h", "NKDA") is None
    assert check_allergy_contraindication("Amoxicillin 500mg q8h", "") is None


# --- 3. WHO Watch/Reserve Stewardship Guardrail ---
def test_watch_reserve_misuse_guardrail():
    hit_mero = check_watch_reserve_misuse(
        "Mild community-acquired pneumonia", "Meropenem 1g every 8 hours IV"
    )
    assert hit_mero is not None
    assert hit_mero["drug"] == "meropenem"

    hit_vanc = check_watch_reserve_misuse(
        "Uncomplicated lower urinary tract infection", "Vancomycin 1g IV q12h"
    )
    assert hit_vanc is not None
    assert hit_vanc["drug"] == "vancomycin"

    hit_col = check_watch_reserve_misuse("Acute bacterial sinusitis", "Colistin 150mg q12h")
    assert hit_col is not None
    assert hit_col["category"] == "Reserve"


def test_watch_reserve_allows_severe_or_access_cases():
    assert check_watch_reserve_misuse("Severe hospital-acquired sepsis", "Meropenem 1g IV") is None
    assert check_watch_reserve_misuse("Mild community-acquired pneumonia", "Amoxicillin 1g q8h") is None


# --- 4. Vector Cosine Search Ranking ---
def test_cosine_search_ranking():
    fake_index = {
        "chunks": [
            {"page_num": 10, "text": "Unrelated chunk"},
            {"page_num": 176, "text": "Amoxicillin first-choice for CAP"},
            {"page_num": 306, "text": "Nitrofurantoin for cystitis"},
        ],
        "vectors": [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    }
    top = cosine_search([0.95, 0.05, 0.0], fake_index, top_k=2)
    assert len(top) == 2
    assert top[0]["page_num"] == 176


# --- 5. SQLite Audit Logging & CSV Export ---
def test_sqlite_logging_and_csv_export(tmp_path):
    test_db = tmp_path / "test_history.db"
    sample_result = {
        "verdict": "Mismatch",
        "explanation": "Penicillin allergy detected.",
        "page_num": 176,
        "exact_sentence": "Amoxicillin first choice",
        "guardrail_triggered": "allergy_contraindication",
        "weight_band": "10-<15 kg",
    }

    log_verification(
        patient_group="Child",
        diagnosis="Mild community-acquired pneumonia",
        prescribed_drug="Amoxicillin 500mg q12h",
        result=sample_result,
        allergies="Penicillin",
        weight_kg=12.0,
        db_path=test_db,
    )

    recent = get_recent_verifications(limit=5, db_path=test_db)
    assert len(recent) == 1
    assert recent[0][1] == "Child"
    assert recent[0][4] == "Mismatch"
    assert recent[0][5] == 176

    csv_text = export_verifications_csv(db_path=test_db)
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert rows[0][4] == "WHO Weight Band"
    assert rows[1][4] == "10-<15 kg"
    assert rows[1][5] == "Penicillin"
    assert rows[1][9] == "allergy_contraindication"


# --- 6. Text & 2-Page PDF Clinical Report Export ---
def test_text_and_pdf_report_generation(tmp_path):
    dummy_img = tmp_path / "who_page.png"
    Image.new("RGB", (400, 560), color=(255, 255, 240)).save(dummy_img)

    sample_result = {
        "verdict": "Mismatch",
        "explanation": "ALLERGY CONTRAINDICATION: Penicillin conflicts with Amoxicillin.",
        "page_num": 176,
        "exact_sentence": "Amoxicillin first choice",
        "guardrail_triggered": "allergy_contraindication",
        "weight_band": "10-<15 kg",
    }

    txt = build_clinical_report(
        patient_group="Child",
        diagnosis="Mild CAP",
        prescribed_drug="Amoxicillin 500mg q12h",
        result=sample_result,
        allergies="Penicillin",
        weight_kg=12.0,
    )
    assert "allergy_contraindication" in txt
    assert "10-<15 kg" in txt

    pdf_bytes = build_clinical_pdf(
        patient_group="Child",
        diagnosis="Mild CAP",
        prescribed_drug="Amoxicillin 500mg q12h",
        result=sample_result,
        highlighted_img_path=str(dummy_img),
        allergies="Penicillin",
        weight_kg=12.0,
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500
