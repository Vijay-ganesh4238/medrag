import json
import sys
from pathlib import Path
import cv2
import easyocr
from langchain_ollama import ChatOllama

LLM_MODEL = "llama3.2"
_READER = None


def get_ocr_reader():
    """Load EasyOCR once and reuse it across calls (downloads ~60MB model on first run)."""
    global _READER
    if _READER is None:
        _READER = easyocr.Reader(["en"], gpu=False)
    return _READER


def preprocess_image(image_path):
    """Improve contrast and readability for phone photos and scanned prescriptions."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
    return denoised


def extract_raw_text(image_path):
    """Run offline EasyOCR on a preprocessed prescription image."""
    processed = preprocess_image(image_path)
    reader = get_ocr_reader()
    lines = reader.readtext(processed, detail=0, paragraph=False)
    return "\n".join(line.strip() for line in lines if line.strip())


def extract_prescription_details(image_path):
    """
    Extract raw text from a prescription image and structure it with local llama3.2.

    Returns:
        {
            "raw_text": str,
            "prescribed_drug": str,
            "diagnosis": str
        }
    """
    raw_text = extract_raw_text(image_path)
    if not raw_text:
        return {
            "raw_text": "",
            "prescribed_drug": "",
            "diagnosis": "",
        }

    prompt = f"""You are a clinical text parser.
Extract the prescribed medicine (including strength/dosage if present) and any mentioned diagnosis from the OCR text below.
If a field is not present, return an empty string "".

OCR Text:
{raw_text}

Return ONLY valid JSON with these exact two keys:
{{
  "prescribed_drug": "e.g., Amoxicillin 500mg",
  "diagnosis": "e.g., Community-acquired pneumonia or empty string"
}}"""

    llm = ChatOllama(model=LLM_MODEL, temperature=0, format="json")
    response = llm.invoke(prompt)

    try:
        parsed = json.loads(response.content)
    except json.JSONDecodeError:
        parsed = {"prescribed_drug": raw_text.splitlines()[0], "diagnosis": ""}

    return {
        "raw_text": raw_text,
        "prescribed_drug": str(parsed.get("prescribed_drug", "")).strip(),
        "diagnosis": str(parsed.get("diagnosis", "")).strip(),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src\\ocr_engine.py <path_to_prescription_image>")
        sys.exit(1)

    img_file = Path(sys.argv[1])
    if not img_file.exists():
        raise FileNotFoundError(f"Image not found: {img_file}")

    print(f"Running offline OCR on {img_file}...")
    output = extract_prescription_details(img_file)
    print(json.dumps(output, indent=2))
