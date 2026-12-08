from PIL import Image, ImageDraw
import pypdfium2 as pdfium


def highlight_pdf_page(pdf_path, page_num, search_phrase, output_path="temp_page.png"):
    pdf = pdfium.PdfDocument(pdf_path)

    if page_num < 1 or page_num > len(pdf):
        pdf.close()
        return None, 0

    page = pdf[page_num - 1]
    bitmap = page.render(scale=2.0)
    img = bitmap.to_pil().convert("RGB")

    textpage = page.get_textpage()
    full_text = textpage.get_text_range() or ""
    match_count = full_text.lower().count(search_phrase.lower()) if search_phrase.strip() else 0

    # Highlight matching text bounding boxes if available
    draw = ImageDraw.Draw(img, "RGBA")
    if search_phrase.strip():
        searcher = textpage.search(search_phrase, match_case=False, match_whole_word=False)
        while True:
            rect = searcher.get_next()
            if rect is None:
                break
            # Convert PDF bottom-left coords to top-left rendered image coords
            left, bottom, right, top = rect
            px_left = left * 2.0
            px_right = right * 2.0
            px_top = img.height - (top * 2.0)
            px_bottom = img.height - (bottom * 2.0)
            draw.rectangle([px_left, px_top, px_right, px_bottom], fill=(255, 255, 0, 90), outline=(255, 0, 0, 255), width=3)

    img.save(output_path)
    textpage.close()
    page.close()
    pdf.close()
    return output_path, match_count