import os
from pathlib import Path
import streamlit as st
from src.audit import (
    build_clinical_report,
    check_ollama_status,
    get_recent_verifications,
    log_verification,
)
from src.pdf_highlighter import highlight_pdf_page
from src.rag_engine import verify_prescription

PDF_PATH = "data/who_aware.pdf"
INDEX_PATH = "data/vector_index.pkl"
UPLOAD_DIR = Path("data/uploads")

st.set_page_config(page_title="MedRAG - Offline Clinical Verifier", layout="wide")
st.title("MedRAG: Offline Multimodal Clinical Verifier")
st.caption("100% Local Execution | Chest X-Ray + Prescription OCR + WHO AWaRe Evidence")

ollama_ok, missing_models = check_ollama_status()
if not ollama_ok:
    st.error(
        "Ollama is not running on 127.0.0.1:11434. Open Ollama from the Start menu or run `ollama serve`."
    )
elif missing_models:
    st.warning(f"Missing local Ollama models: {', '.join(missing_models)}")

if "diagnosis" not in st.session_state:
    st.session_state["diagnosis"] = "Community-acquired pneumonia"
if "prescribed_drug" not in st.session_state:
    st.session_state["prescribed_drug"] = "Amoxicillin 500mg every 8 hours"
if "allergies" not in st.session_state:
    st.session_state["allergies"] = ""
if "ocr_raw_text" not in st.session_state:
    st.session_state["ocr_raw_text"] = ""
if "xray_result" not in st.session_state:
    st.session_state["xray_result"] = None
if "last_verification" not in st.session_state:
    st.session_state["last_verification"] = None

with st.sidebar:
    st.header("1. Chest X-Ray Vision (Optional)")
    uploaded_xray = st.file_uploader(
        "Upload chest X-ray",
        type=["png", "jpg", "jpeg"],
        key="xray_uploader",
        help="Predicts diagnosis locally using DenseNet-121 (TorchXRayVision).",
    )

    if uploaded_xray is not None:
        st.image(uploaded_xray, caption="Uploaded Chest X-Ray", width="stretch")
        if st.button("Analyze Chest X-Ray", width="stretch"):
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            ext = Path(uploaded_xray.name).suffix or ".jpg"
            saved_xray_path = UPLOAD_DIR / f"latest_xray{ext}"
            saved_xray_path.write_bytes(uploaded_xray.getbuffer())

            try:
                with st.spinner("Running local DenseNet-121 chest X-ray analysis..."):
                    from src.vision_model import analyze_chest_xray
                    xray_out = analyze_chest_xray(saved_xray_path)

                st.session_state["xray_result"] = xray_out
                st.session_state["diagnosis"] = xray_out["predicted_diagnosis"]
                st.success(f"Diagnosis auto-filled: {xray_out['predicted_diagnosis']}")
            except Exception as err:
                st.error(f"X-ray analysis failed: {err}")

    if st.session_state["xray_result"]:
        xr = st.session_state["xray_result"]
        with st.expander("View X-Ray Findings"):
            st.write(f"**Pneumonia Probability:** {xr['pneumonia_probability']}%")
            for item in xr["top_findings"]:
                st.write(f"- {item['finding']}: {item['confidence_pct']}%")

    st.divider()
    st.header("2. Prescription OCR (Optional)")
    uploaded_rx = st.file_uploader(
        "Upload prescription photo",
        type=["png", "jpg", "jpeg"],
        key="rx_uploader",
        help="Extracts medicine and dosage locally using OpenCV + EasyOCR.",
    )

    if uploaded_rx is not None:
        st.image(uploaded_rx, caption="Uploaded Prescription", width="stretch")
        if st.button("Extract via Offline OCR", width="stretch"):
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            ext = Path(uploaded_rx.name).suffix or ".jpg"
            saved_rx_path = UPLOAD_DIR / f"latest_rx{ext}"
            saved_rx_path.write_bytes(uploaded_rx.getbuffer())

            try:
                with st.spinner("Running local OpenCV + EasyOCR + Llama 3.2 parsing..."):
                    from src.ocr_engine import extract_prescription_details
                    ocr_out = extract_prescription_details(saved_rx_path)

                st.session_state["ocr_raw_text"] = ocr_out["raw_text"]
                if ocr_out["prescribed_drug"]:
                    st.session_state["prescribed_drug"] = ocr_out["prescribed_drug"]
                if ocr_out["diagnosis"] and st.session_state["xray_result"] is None:
                    st.session_state["diagnosis"] = ocr_out["diagnosis"]

                st.success("Prescription fields auto-filled below.")
            except Exception as err:
                st.error(f"OCR failed: {err}")

    if st.session_state["ocr_raw_text"]:
        with st.expander("View Raw OCR Text"):
            st.text(st.session_state["ocr_raw_text"])

    st.divider()
    st.header("3. Clinical Verification")
    patient_group = st.selectbox("Patient Group", ["Adult", "Child"])

    weight_kg = None
    if patient_group == "Child":
        weight_kg = st.number_input(
            "Child Weight (kg)",
            min_value=1.0,
            max_value=80.0,
            value=12.0,
            step=0.5,
            help="Automatically maps to WHO AWaRe pediatric weight bands.",
        )

    allergies = st.text_input(
        "Known Allergies (Optional)",
        key="allergies",
        placeholder="e.g., Penicillin, Sulfa",
    )
    diagnosis = st.text_input("Diagnosis", key="diagnosis")
    prescribed_drug = st.text_input("Prescribed Medicine & Dosage", key="prescribed_drug")
    verify_btn = st.button("Verify Prescription", type="primary", width="stretch")

    st.divider()
    st.markdown("**System Status**")
    if ollama_ok and not missing_models:
        st.write("Ollama Engine: Ready")
    elif ollama_ok:
        st.write(f"Ollama Engine: Missing {', '.join(missing_models)}")
    else:
        st.write("Ollama Engine: Not Running")
    st.write("WHO PDF:", "Ready" if Path(PDF_PATH).exists() else "Missing")
    st.write("Vector Index:", "Ready" if Path(INDEX_PATH).exists() else "Run build_index.py")

col_left, col_right = st.columns([1, 1.2])

if verify_btn:
    if not ollama_ok:
        st.error("Start Ollama first before verifying prescriptions.")
    elif not Path(INDEX_PATH).exists():
        st.error("Vector index missing. Run 'python build_index.py' first.")
    elif not diagnosis.strip() or not prescribed_drug.strip():
        st.warning("Enter both a diagnosis and a prescribed medicine.")
    else:
        allergies_clean = allergies.strip()
        with st.spinner(f"Checking WHO AWaRe ({patient_group}) guidelines with Llama 3.2..."):
            result = verify_prescription(
                diagnosis,
                prescribed_drug,
                patient_group=patient_group,
                allergies=allergies_clean,
                weight_kg=weight_kg,
            )

        log_verification(patient_group, diagnosis, prescribed_drug, result)

        xray_summary = None
        if st.session_state["xray_result"]:
            xr = st.session_state["xray_result"]
            top_str = ", ".join(
                f"{item['finding']} ({item['confidence_pct']}%)"
                for item in xr["top_findings"]
            )
            xray_summary = f"Pneumonia Prob: {xr['pneumonia_probability']}% | {top_str}"

        report_text = build_clinical_report(
            patient_group,
            diagnosis,
            prescribed_drug,
            result,
            xray_findings=xray_summary,
        )

        extra_lines = []
        if weight_kg is not None and result.get("weight_band"):
            extra_lines.append(
                f"Pediatric Weight: {float(weight_kg):g} kg (WHO Band: {result['weight_band']})"
            )
        if allergies_clean:
            extra_lines.append(f"Known Allergies: {allergies_clean}")
        if result.get("guardrail_triggered"):
            extra_lines.append(f"Deterministic Guardrail: {result['guardrail_triggered']}")
        if extra_lines:
            report_text = report_text.rstrip() + "\n" + "\n".join(extra_lines) + "\n"

        img_path, match_count, highlight_err = None, None, None
        try:
            highlight_output = highlight_pdf_page(
                PDF_PATH, result["page_num"], result["exact_sentence"]
            )
            if isinstance(highlight_output, tuple):
                img_path, match_count = highlight_output[0], highlight_output[1]
            else:
                img_path = highlight_output
        except Exception as err:
            highlight_err = str(err)

        st.session_state["last_verification"] = {
            "patient_group": patient_group,
            "weight_kg": weight_kg,
            "allergies": allergies_clean,
            "diagnosis": diagnosis,
            "prescribed_drug": prescribed_drug,
            "result": result,
            "report_text": report_text,
            "img_path": str(img_path) if img_path else None,
            "match_count": match_count,
            "highlight_err": highlight_err,
        }

last = st.session_state["last_verification"]
if last:
    result = last["result"]
    verdict = result["verdict"]
    explanation = result["explanation"]
    page_num = result["page_num"]
    exact_sentence = result["exact_sentence"]
    guardrail = result.get("guardrail_triggered")
    weight_band = result.get("weight_band")

    with col_left:
        st.subheader("Clinical Safety Assessment")
        if verdict.lower() == "safe":
            st.success(f"Verdict: {verdict}")
        elif verdict.lower() == "mismatch":
            st.error(f"Verdict: {verdict}")
        else:
            st.warning(f"Verdict: {verdict}")

        if guardrail == "allergy_contraindication":
            st.error("Deterministic Safety Guardrail Triggered: Allergy Contraindication")
        elif guardrail == "viral_infection":
            st.warning("Deterministic Safety Guardrail Triggered: Viral Infection")

        patient_display = last["patient_group"]
        if last.get("weight_kg") is not None and weight_band:
            patient_display += f" ({float(last['weight_kg']):g} kg — WHO Band: {weight_band})"
        st.markdown(f"**Patient Group:** {patient_display}")
        st.markdown(f"**Known Allergies:** {last.get('allergies') or 'None reported'}")
        st.markdown(f"**Diagnosis:** {last['diagnosis']}")
        st.markdown(f"**Prescribed Medicine:** {last['prescribed_drug']}")
        st.markdown("**WHO Clinical Reasoning:**")
        st.write(explanation)
        st.info(f"Cited WHO Page: {page_num} | Highlight Target: \"{exact_sentence}\"")

        st.download_button(
            label="Download Clinical Verification Report (.txt)",
            data=last["report_text"],
            file_name="medrag_clinical_report.txt",
            mime="text/plain",
            width="stretch",
        )

    with col_right:
        st.subheader(f"WHO AWaRe Textbook Evidence (Page {page_num})")
        if last["highlight_err"]:
            st.error(f"Highlighter error: {last['highlight_err']}")
        elif last["img_path"] and os.path.exists(last["img_path"]):
            st.image(last["img_path"], width="stretch")
            if last["match_count"] == 0:
                st.caption("Exact phrase wrapped across lines; showing cited WHO reference page.")
        else:
            st.warning("Could not render highlighted PDF image.")
else:
    with col_left:
        st.info("Upload an X-ray and/or prescription in the sidebar, then click Verify Prescription.")
    with col_right:
        st.info("The cited WHO AWaRe textbook page with yellow highlighting will appear here.")

with st.sidebar:
    st.divider()
    with st.expander("Recent Verification History", expanded=False):
        history = get_recent_verifications(limit=5)
        if not history:
            st.caption("No local checks logged yet.")
        else:
            for ts, grp, diag, med, verd, pg in history:
                st.markdown(f"**{verd}** — {diag} ({grp})  \n`{med}` · WHO p.{pg} · _{ts}_")