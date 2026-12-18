import re
import subprocess
from pathlib import Path


def _save_pages(pdf, count, render):
    paths = []
    for page in range(1, count + 1):
        suffix = f"_page_{page}" if count > 1 else ""
        path = pdf.with_name(f"{pdf.stem}{suffix}.png")
        if not path.is_file():
            data = render(page)
            with path.open("xb") as output:
                output.write(data)
        paths.append(path)
    return paths


def _poppler(pdf, dpi):
    def render(page):
        return subprocess.check_output([
            "pdftoppm", "-png", "-r", str(dpi), "-f", str(page), "-singlefile", pdf
        ])

    try:
        info = subprocess.check_output(["pdfinfo", pdf])
        pages = re.search(rb"^Pages:\s+(\d+)", info, re.MULTILINE)
        if not pages:
            raise ValueError(f"Could not read the page count for {pdf}")
        return _save_pages(pdf, int(pages[1]), render)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Install PyMuPDF with %pip install pymupdf in the notebook "
            "or add Poppler's pdfinfo and pdftoppm to PATH."
        ) from exc


def png_paths(pdf, dpi=300) -> list[Path]:
    pdf = Path(pdf)
    if not pdf.is_file():
        raise FileNotFoundError(pdf)
    if not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi must be a positive integer")

    try:
        import pymupdf
    except ImportError:
        return _poppler(pdf, dpi)

    with pymupdf.open(pdf) as document:
        def render(page):
            return document[page - 1].get_pixmap(dpi=dpi, alpha=False).tobytes("png")

        return _save_pages(pdf, len(document), render)
