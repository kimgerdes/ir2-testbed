from pathlib import Path
import pandas as pd
import pymupdf as pdf
from docling.document_converter import DocumentConverter

ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "data" / "pdfs"
IMG_PATH = ROOT / "data" / "Pages" / "Images"
TXT_PATH = ROOT / "data" / "Pages" / "Texts"

PDF_PATH.mkdir(parents=True, exist_ok=True)
IMG_PATH.mkdir(parents=True, exist_ok=True)
TXT_PATH.mkdir(parents=True, exist_ok=True)


def image_preprocessing(pdf_file_path: Path):
    """Render each PDF page to a 150-DPI RGB PNG."""
    paper = pdf.open(pdf_file_path)
    paper_name = pdf_file_path.stem

    for page_idx, page in enumerate(paper):
        page_image_path = IMG_PATH / f"{paper_name}_page_{page_idx + 1:03d}.png"
        if not page_image_path.exists():
            image = page.get_pixmap(dpi=150, colorspace=pdf.csRGB, alpha=False)
            image.save(str(page_image_path))


def text_preprocessing(pdf_file_path: Path, converter: DocumentConverter):
    """Extract per-page text with Docling and save one Markdown file per page."""
    paper_name = pdf_file_path.stem
    existing = list(TXT_PATH.glob(f"{paper_name}_page_*.md"))
    if existing:
        return

    result = converter.convert(str(pdf_file_path))
    page_text = {}

    for item, _ in result.document.iterate_items():
        if not item.prov:
            continue
        if hasattr(item, "text") and item.text:
            content = item.text
        elif hasattr(item, "export_to_markdown"):
            # Preserve Docling TableItem cell contents (TableItem has no .text attribute)
            content = item.export_to_markdown(doc=result.document)
        else:
            continue
        for prov in item.prov:
            page_no = prov.page_no
            page_text.setdefault(page_no, []).append(content)

    for page_no, texts in page_text.items():
        text_file_path = TXT_PATH / f"{paper_name}_page_{page_no:03d}.md"
        text_file_path.write_text("\n".join(texts), encoding="utf-8")


if __name__ == "__main__":
    pdf_files = sorted(PDF_PATH.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {PDF_PATH}. Run python testbed/download_papers.py first.")

    for pdf_file in pdf_files:
        image_preprocessing(pdf_file)

    converter = DocumentConverter()
    for pdf_file in pdf_files:
        text_preprocessing(pdf_file, converter)

    rows = []
    for md_file in sorted(TXT_PATH.glob("*.md")):
        rows.append({
            "page_id": md_file.stem,
            "page_text": md_file.read_text(encoding="utf-8"),
        })

    df_text = pd.DataFrame(rows, columns=["page_id", "page_text"])
    out_csv = TXT_PATH / "pages_text.csv"
    df_text.to_csv(out_csv, index=False)
    print(f"Saved {len(list(IMG_PATH.glob('*.png')))} PNGs in {IMG_PATH}")
    print(f"Saved {len(df_text)} pages to {out_csv}")
