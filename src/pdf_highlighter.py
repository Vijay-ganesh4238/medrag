import re
import textwrap
from pathlib import Path
import pdfplumber
from PIL import Image, ImageDraw, ImageFont

OUTPUT_DIR = Path("data/highlighted_pages")
_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was",
    "were", "not", "into", "can", "may", "use", "used", "should", "must",
}


def _norm(token):
    return re.sub(r"[^a-z0-9]+", "", str(token).lower())


def _merge_line_boxes(matched_words, y_tol=4.0):
    if not matched_words:
        return []
    boxes = []
    cur = {
        "x0": float(matched_words[0]["x0"]),
        "top": float(matched_words[0]["top"]),
        "x1": float(matched_words[0]["x1"]),
        "bottom": float(matched_words[0]["bottom"]),
    }
    for w in matched_words[1:]:
        w_top = float(w["top"])
        if abs(w_top - cur["top"]) <= y_tol:
            cur["x0"] = min(cur["x0"], float(w["x0"]))
            cur["top"] = min(cur["top"], w_top)
            cur["x1"] = max(cur["x1"], float(w["x1"]))
            cur["bottom"] = max(cur["bottom"], float(w["bottom"]))
        else:
            boxes.append(cur)
            cur = {
                "x0": float(w["x0"]),
                "top": w_top,
                "x1": float(w["x1"]),
                "bottom": float(w["bottom"]),
            }
    boxes.append(cur)
    return boxes


def _find_phrase_boxes(words, phrase):
    if not words or not phrase:
        return [], 0

    phrase_tokens = [_norm(t) for t in str(phrase).split() if _norm(t)]
    if not phrase_tokens:
        return [], 0

    page_tokens = [_norm(w["text"]) for w in words]
    n_words = len(page_tokens)

    # 1. Exact contiguous phrase match (or longest contiguous sub-phrase down to 3 words)
    min_win = min(3, len(phrase_tokens))
    for win in range(len(phrase_tokens), min_win - 1, -1):
        sub_targets = [
            phrase_tokens[i : i + win]
            for i in range(len(phrase_tokens) - win + 1)
        ]
        matched_spans = []
        for idx in range(n_words - win + 1):
            window = page_tokens[idx : idx + win]
            if window in sub_targets:
                matched_spans.append(words[idx : idx + win])
        if matched_spans:
            boxes = []
            for span in matched_spans:
                boxes.extend(_merge_line_boxes(span))
            return boxes, len(matched_spans)

    # 2. Fallback: match distinctive keywords (e.g., drug name)
    keywords = [t for t in phrase_tokens if len(t) >= 5 and t not in _STOP_WORDS]
    if not keywords:
        keywords = phrase_tokens[:1]
    hit_words = [w for w, tok in zip(words, page_tokens) if tok in keywords]
    if hit_words:
        boxes = [
            {
                "x0": float(w["x0"]),
                "top": float(w["top"]),
                "x1": float(w["x1"]),
                "bottom": float(w["bottom"]),
            }
            for w in hit_words
        ]
        return boxes, len(hit_words)

    return [], 0


def _render_pdf_page_image(pdf_path, page_idx):
    import pypdfium2 as pdfium

    pdf_doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = pdf_doc[page_idx]
        bitmap = page.render(scale=2.0)
        return bitmap.to_pil().convert("RGBA")
    finally:
        pdf_doc.close()


def _render_text_fallback_image(page_text, page_num, phrase):
    width, height = 1240, 1754
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    try:
        title_font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 30)
        body_font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
    except Exception:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()

    draw.rectangle([0, 0, width, 90], fill=(23, 48, 87))
    draw.text(
        (40, 28),
        f"WHO AWaRe Textbook Evidence - Page {page_num} (Text Renderer)",
        fill="white",
        font=title_font,
    )

    tokens = [t for t in (_norm(x) for x in str(phrase).split()) if len(t) >= 4 and t not in _STOP_WORDS]
    y = 120
    match_count = 0
    for raw_line in (page_text or "").splitlines():
        wrapped = textwrap.wrap(raw_line, width=92) or [""]
        for line in wrapped:
            if y > height - 60:
                break
            line_norm = _norm(line)
            if tokens and any(tok in line_norm for tok in tokens):
                draw.rectangle([36, y - 2, width - 36, y + 28], fill=(255, 245, 130))
                match_count += 1
            draw.text((44, y), line, fill=(25, 25, 25), font=body_font)
            y += 30

    return img, match_count


def highlight_pdf_page(pdf_path, page_num, phrase="", output_path=None):
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"WHO PDF not found at {pdf_file}")

    page_idx = int(page_num) - 1
    with pdfplumber.open(str(pdf_file)) as pdf:
        if page_idx < 0 or page_idx >= len(pdf.pages):
            return None, 0
        plumber_page = pdf.pages[page_idx]
        page_w = float(plumber_page.width)
        page_h = float(plumber_page.height)
        words = plumber_page.extract_words(use_text_flow=True)
        page_text = plumber_page.extract_text() or ""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = Path(output_path) if output_path else OUTPUT_DIR / f"page_{page_num}.png"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    boxes, match_count = _find_phrase_boxes(words, phrase)

    try:
        base_img = _render_pdf_page_image(pdf_file, page_idx)
        scale_x = base_img.width / page_w
        scale_y = base_img.height / page_h

        overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        pad = 3
        for b in boxes:
            rect = [
                max(0, b["x0"] * scale_x - pad),
                max(0, b["top"] * scale_y - pad),
                min(base_img.width, b["x1"] * scale_x + pad),
                min(base_img.height, b["bottom"] * scale_y + pad),
            ]
            draw.rectangle(
                rect,
                fill=(255, 240, 0, 115),
                outline=(225, 180, 0, 210),
                width=2,
            )

        final_img = Image.alpha_composite(base_img, overlay).convert("RGB")
        final_img.save(str(out_file))
        return str(out_file), match_count
    except Exception:
        fallback_img, fallback_matches = _render_text_fallback_image(
            page_text, page_num, phrase
        )
        fallback_img.save(str(out_file))
        return str(out_file), fallback_matches