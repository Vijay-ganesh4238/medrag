import os
from pathlib import Path
import streamlit as st
from src.rag_engine import verify_prescription
from src.pdf_highlighter import highlight_pdf_page

PDF_PATH = "data/who_aware.pdf"
INDEX_PATH = "data/vector_index.pkl"
UPLOAD_DIR = Path("data/uploads")

st.set_page_config(page_title="MedRAG - Offline Clinical Verifier", layout="wide")
st.title("MedRAG: Offline Multimodal Clinical Verifier")
st.caption("100% Local Execution | Chest X-Ray + Prescription OCR + WHO AWaRe Evidence")

if "diagnosis" not in st.session_state:
    st.session_state["diagnosis"] = "Community-acquired pneumonia"
if "prescribed_drug" not in st.session_state:
    st.session_state["prescribed_drug"] = "Amoxicillin 500mg every 8 hours"
if "ocr_raw_text" not in st.session_state:
    st.session_state["ocr_raw_text"] = ""
if "xray_result" not in st.session_state:
    st.session_state["xray_result"] = None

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
    diagnosis = st.text_input("Diagnosis", key="diagnosis")
    prescribed_drug = st.text_input("Prescribed Medicine & Dosage", key="prescribed_drug")
    verify_btn = st.button("Verify Prescription", type="primary", width="stretch")

    st.divider()
    st.markdown("**System Status**")
    st.write("WHO PDF:", "Ready" if Path(PDF_PATH).exists() else "Missing")
    st.write("Vector Index:", "Ready" if Path(INDEX_PATH).exists() else "Run build_index.py")

col_left, col_right = st.columns([1, 1.2])

if verify_btn:
    if not Path(INDEX_PATH).exists():
        st.error("Vector index missing. Run 'python build_index.py' first.")
    elif not diagnosis.strip() or not prescribed_drug.strip():
        st.warning("Enter both a diagnosis and a prescribed medicine.")
    else:
        with st.spinner(f"Checking WHO AWaRe ({patient_group}) guidelines with Llama 3.2..."):
            result = verify_prescription(
                diagnosis,
                prescribed_drug,
                patient_group=patient_group,
            )

        verdict = result["verdict"]
        explanation = result["explanation"]
        page_num = result["page_num"]
        exact_sentence = result["exact_sentence"]

        with col_left:
            st.subheader("Clinical Safety Assessment")
            if verdict.lower() == "safe":
                st.success(f"Verdict: {verdict}")
            elif verdict.lower() == "mismatch":
                st.error(f"Verdict: {verdict}")
            else:
                st.warning(f"Verdict: {verdict}")

            st.markdown(f"**Patient Group:** {patient_group}")
            st.markdown(f"**Diagnosis:** {diagnosis}")
            st.markdown(f"**Prescribed Medicine:** {prescribed_drug}")
            st.markdown("**WHO Clinical Reasoning:**")
            st.write(explanation)
            st.info(f"Cited WHO Page: {page_num} | Highlight Target: \"{exact_sentence}\"")

        with col_right:
            st.subheader(f"WHO AWaRe Textbook Evidence (Page {page_num})")
            try:
                highlight_output = highlight_pdf_page(PDF_PATH, page_num, exact_sentence)

                if isinstance(highlight_output, tuple):
                    img_path, match_count = highlight_output[0], highlight_output[1]
                else:
                    img_path, match_count = highlight_output, None

                if img_path and os.path.exists(str(img_path)):
                    st.image(str(img_path), width="stretch")
                    if match_count == 0:
                        st.caption("Exact phrase wrapped across lines; showing cited WHO reference page.")
                else:
                    st.warning("Could not render highlighted PDF image.")
            except Exception as err:
                st.error(f"Highlighter error: {err}")
else:
    with col_left:
        st.info("Upload an X-ray and/or prescription in the sidebar, then click Verify Prescription.")
    with col_right:
        st.info("The cited WHO AWaRe textbook page with yellow highlighting will appear here.")
