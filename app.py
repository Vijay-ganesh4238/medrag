import os
import streamlit as st
from src.pdf_highlighter import highlight_pdf_page

st.set_page_config(page_title="MedRAG Clinical Assistant", layout="wide")
st.title("MedRAG: Offline Multimodal Clinical Decision Support")

PDF_PATH = os.path.join("data", "who_pdfs", "who_aware.pdf")

with st.sidebar:
    st.header("1. Upload Patient Inputs")
    xray_file = st.file_uploader("Upload Chest X-Ray", type=["png", "jpg", "jpeg"])
    rx_file = st.file_uploader("Upload Prescription", type=["png", "jpg", "jpeg"])

    st.divider()
    st.header("2. Test PDF Proof")
    test_page = st.number_input("WHO PDF Page Number", min_value=1, value=1, step=1)
    test_phrase = st.text_input("Word or Phrase to Highlight", value="antibiotic")

    analyze_btn = st.button("Analyze Case", type="primary")

if analyze_btn:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Clinical Analysis Report")

        if xray_file:
            st.image(xray_file, caption="Uploaded Chest X-Ray", width=250)

        st.info("**X-Ray Screening (ResNet-18 Placeholder):** PNEUMONIA (94.2% confidence)")
        st.text_area(
            "Extracted Prescription Text (OCR Placeholder):",
            value="Rx: Amoxicillin 500mg TDS for 5 days",
            height=80
        )

        st.success(
            "**WHO Guideline Verification (RAG Placeholder):**\n\n"
            "Prescribed drug (Amoxicillin) aligns with WHO AWaRe first-choice treatment "
            "for mild Community-Acquired Pneumonia. See highlighted textbook proof on the right."
        )

    with col2:
        st.subheader("Visual Source Verification")

        if not os.path.exists(PDF_PATH):
            st.error(f"PDF not found at `{PDF_PATH}`. Put a PDF there and try again.")
        else:
            img_path, match_count = highlight_pdf_page(PDF_PATH, test_page, test_phrase)
            if img_path:
                st.caption(f"Source: who_aware.pdf | Page {test_page} | Highlights found: {match_count}")
                st.image(img_path)
            else:
                st.warning("Page number is out of range for this PDF.")
else:
    st.info("Upload an X-ray or prescription in the left sidebar and click **Analyze Case** to run.")
