from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.audit import (
    DB_PATH as DEFAULT_DB_PATH,
    build_clinical_pdf,
    check_ollama_status,
    export_verifications_csv,
    get_recent_verifications,
    log_verification,
)
from src.clinical_guardrails import apply_clinical_guardrails
from src.pdf_highlighter import highlight_pdf_page
from src.rag_engine import INDEX_FILE, verify_prescription
from src.api_hardening import attach_api_hardening

PDF_PATH = Path("data/who_aware.pdf")
DB_PATH = Path(DEFAULT_DB_PATH)

app = FastAPI(
    title="MedRAG Clinical Decision-Support API",
    version="1.3.0",
    description="100% local WHO AWaRe prescription verification, deterministic DDI/renal/allergy guardrails, visual PDF evidence, and audit exports.",
    
)
attach_api_hardening(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class VerifyRequest(BaseModel):
    diagnosis: str = Field(..., min_length=2, examples=["Mild community-acquired pneumonia"])
    prescribed_drug: str = Field(..., min_length=2, examples=["Amoxicillin 1g every 8 hours"])
    patient_group: Literal["Adult", "Child"] = "Adult"
    allergies: str = Field(default="", examples=["Penicillin"])
    weight_kg: float | None = Field(default=None, gt=0, le=200, examples=[12.0])
    current_medications: str = Field(default="", examples=["Warfarin"])
    egfr: float | None = Field(default=None, ge=1, le=200, examples=[25.0])


class VerifyResponse(BaseModel):
    verdict: str
    explanation: str
    page_num: int
    exact_sentence: str
    retrieved_pages: list[int]
    guardrail_triggered: str | None = None
    weight_band: str | None = None
    safety_alerts: list[str] = Field(default_factory=list)


class EvidenceRequest(BaseModel):
    page_num: int = Field(..., ge=1)
    exact_sentence: str = Field(default="")


@app.get("/health")
def health_check():
    ollama_ok, missing_models = check_ollama_status()
    return {
        "status": "ok" if (ollama_ok and not missing_models and Path(INDEX_FILE).exists()) else "degraded",
        "ollama_running": ollama_ok,
        "missing_models": missing_models,
        "who_pdf_ready": PDF_PATH.exists(),
        "vector_index_ready": Path(INDEX_FILE).exists(),
    }


@app.post("/verify", response_model=VerifyResponse)
def verify_endpoint(payload: VerifyRequest):
    try:
        raw_result = verify_prescription(
            diagnosis=payload.diagnosis,
            prescribed_drug=payload.prescribed_drug,
            patient_group=payload.patient_group,
            allergies=payload.allergies,
            weight_kg=payload.weight_kg,
        )
    except FileNotFoundError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(status_code=503, detail=f"Verification failed: {err}") from err

    result = apply_clinical_guardrails(
        raw_result,
        prescribed_drug=payload.prescribed_drug,
        current_medications=payload.current_medications,
        egfr=payload.egfr,
    )

    log_verification(
        patient_group=payload.patient_group,
        diagnosis=payload.diagnosis,
        prescribed_drug=payload.prescribed_drug,
        result=result,
        allergies=payload.allergies,
        weight_kg=payload.weight_kg,
        db_path=DB_PATH,
    )
    return result


@app.post("/evidence/image")
def evidence_image_endpoint(payload: EvidenceRequest):
    if not PDF_PATH.exists():
        raise HTTPException(status_code=404, detail="WHO AWaRe PDF not found.")
    try:
        out = highlight_pdf_page(PDF_PATH, payload.page_num, payload.exact_sentence)
        img_path = Path(out[0] if isinstance(out, tuple) else out)
        if not img_path.exists():
            raise FileNotFoundError("Highlighted image file was not created.")
        return Response(content=img_path.read_bytes(), media_type="image/png")
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Evidence highlight failed: {err}") from err


@app.post("/report/pdf")
def report_pdf_endpoint(payload: VerifyRequest):
    try:
        raw_result = verify_prescription(
            diagnosis=payload.diagnosis,
            prescribed_drug=payload.prescribed_drug,
            patient_group=payload.patient_group,
            allergies=payload.allergies,
            weight_kg=payload.weight_kg,
        )
    except Exception as err:
        raise HTTPException(status_code=503, detail=f"Verification failed: {err}") from err

    result = apply_clinical_guardrails(
        raw_result,
        prescribed_drug=payload.prescribed_drug,
        current_medications=payload.current_medications,
        egfr=payload.egfr,
    )

    log_verification(
        patient_group=payload.patient_group,
        diagnosis=payload.diagnosis,
        prescribed_drug=payload.prescribed_drug,
        result=result,
        allergies=payload.allergies,
        weight_kg=payload.weight_kg,
        db_path=DB_PATH,
    )

    img_path = None
    if PDF_PATH.exists():
        try:
            out = highlight_pdf_page(PDF_PATH, result["page_num"], result["exact_sentence"])
            img_path = out[0] if isinstance(out, tuple) else out
        except Exception:
            img_path = None

    pdf_bytes = build_clinical_pdf(
        patient_group=payload.patient_group,
        diagnosis=payload.diagnosis,
        prescribed_drug=payload.prescribed_drug,
        result=result,
        highlighted_img_path=img_path,
        allergies=payload.allergies,
        weight_kg=payload.weight_kg,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="medrag_clinical_report.pdf"'},
    )


@app.get("/history")
def get_history(limit: int = Query(default=10, ge=1, le=100)):
    rows = get_recent_verifications(limit=limit, db_path=DB_PATH)
    return [
        {
            "timestamp": ts,
            "patient_group": grp,
            "diagnosis": diag,
            "prescribed_drug": med,
            "verdict": verd,
            "page_num": pg,
        }
        for ts, grp, diag, med, verd, pg in rows
    ]


@app.get("/history/csv")
def get_history_csv():
    csv_text = export_verifications_csv(db_path=DB_PATH)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="medrag_audit_history.csv"'},
    )
