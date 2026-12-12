import pypdfium2 as pdfium
from PIL import Image, ImageDraw

def highlight_pdf_page(pdf_path, page_num, search_phrase, output_path="highlighted_page.png", scale=2.0):
    pdf = pdfium.PdfDocument(pdf_path)
    page = pdf[page_num - 1]
    _, page_height = page.get_size()
    pil_image = page.render(scale=scale).to_pil().convert("RGBA")
    overlay = Image.new("RGBA", pil_image.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    textpage = page.get_textpage()
    searcher = textpage.search(search_phrase, match_case=False, match_whole_word=False)
    match_count = 0
    while True:
        match = searcher.get_next()
        if match is None:
            break
        match_count += 1
        char_index, char_count = match
        for i in range(textpage.count_rects(char_index, char_count)):
            left, bottom, right, top = textpage.get_rect(i)
            box = [left * scale, (page_height - top) * scale, right * scale, (page_height - bottom) * scale]
            draw.rectangle(box, fill=(255, 255, 0, 100), outline=(255, 200, 0, 200))
    Image.alpha_composite(pil_image, overlay).convert("RGB").save(output_path)
    textpage.close()
    page.close()
    pdf.close()
    return output_path, match_count