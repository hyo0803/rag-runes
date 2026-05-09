from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import fitz

from rag_runes.ocr.base import OCRClient
from rag_runes.schema import BookArtifact, ImageAsset, PageContent
from rag_runes.text_utils import normalize_whitespace, rune_density, slugify


_MAX_OCR_DIM = 1600  # px — Ollama 500s on larger images (too much memory)
_MIN_IMG_DIM = 32    # px — skip decorative borders and 1-px rule lines
_PAGE_SCAN_COVERAGE = 0.6   # image covering >60% of page area → background scan
_PAGE_TEXT_MIN_CHARS = 200  # min selectable chars to treat a page as "text-bearing"


def _extract_image_as_png(doc: fitz.Document, xref: int) -> bytes | None:
    """Extract image as PNG, skipping tiny images and downscaling huge ones."""
    try:
        pix = fitz.Pixmap(doc, xref)
        if pix.width < _MIN_IMG_DIM or pix.height < _MIN_IMG_DIM:
            return None
        if pix.n - pix.alpha > 3:  # CMYK or wide-gamut → convert to RGB
            pix = fitz.Pixmap(fitz.csRGB, pix)
        long_side = max(pix.width, pix.height)
        if long_side > _MAX_OCR_DIM:
            # shrink(n) divides both dimensions by n in-place (PyMuPDF built-in)
            pix.shrink(math.ceil(long_side / _MAX_OCR_DIM))
        return pix.tobytes("png")
    except Exception:  # noqa: BLE001
        return None


def _dehyphenate_lines(lines: list[str]) -> list[str]:
    """Merge end-of-line hyphenation: ['сег-', 'ментации'] → ['сегментации']."""
    result: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if (
            i + 1 < len(lines)
            and line.endswith("-")
            and len(line) >= 2
            and line[-2].isalpha()
            and lines[i + 1][:1].islower()
        ):
            result.append(line[:-1] + lines[i + 1])
            i += 2
        else:
            result.append(line)
            i += 1
    return result


class PdfBookIngestor:
    def __init__(self, ocr_client: OCRClient) -> None:
        self.ocr_client = ocr_client

    def ingest(
        self,
        pdf_path: Path,
        image_out_dir: Path,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> BookArtifact:
        if not pdf_path.exists():
            raise FileNotFoundError(pdf_path)

        book_id = slugify(pdf_path.stem)
        image_book_dir = image_out_dir / book_id
        image_book_dir.mkdir(parents=True, exist_ok=True)

        pages: list[PageContent] = []
        images: list[ImageAsset] = []

        with fitz.open(pdf_path) as doc:
            title = (doc.metadata.get("title") or pdf_path.stem).strip()
            total_pages = len(doc)
            for page_idx, page in enumerate(doc, start=1):
                if progress_callback is not None:
                    progress_callback(page_idx, total_pages)
                raw_text = page.get_text("text")
                page_lines = [
                    normalize_whitespace(line)
                    for line in raw_text.splitlines()
                    if normalize_whitespace(line)
                ]
                page_lines = _dehyphenate_lines(page_lines)
                page_text = "\n".join(page_lines)
                page_payload = PageContent(page_num=page_idx, text=page_text)

                # Map xref → coverage fraction (image area / page area)
                page_area = page.rect.width * page.rect.height
                xref_coverage: dict[int, float] = {}
                if page_area > 0:
                    for img_info in page.get_image_info():
                        x = img_info.get("xref", 0)
                        bbox = img_info.get("bbox")
                        if x > 0 and bbox:
                            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                            xref_coverage[x] = (w * h) / page_area

                page_images = page.get_images(full=True)
                for img_idx, image_info in enumerate(page_images, start=1):
                    xref = image_info[0]

                    # Skip background page scans in hybrid PDFs (scan + text layer).
                    # The selectable text is already captured via get_text(); OCR-ing
                    # the blurry scan background adds noise and wastes time.
                    coverage = xref_coverage.get(xref, 0.0)
                    if coverage > _PAGE_SCAN_COVERAGE and len(page_text) > _PAGE_TEXT_MIN_CHARS:
                        continue

                    image_id = f"{book_id}-p{page_idx}-i{img_idx}"
                    image_path = image_book_dir / f"{image_id}.png"
                    ocr_cache = image_path.with_suffix(".ocr.txt")

                    if image_path.exists() and ocr_cache.exists():
                        # Re-ingest: reuse previously extracted image and OCR result
                        ocr_text = ocr_cache.read_text(encoding="utf-8").strip()
                    else:
                        image_bytes = _extract_image_as_png(doc, xref)
                        if not image_bytes:
                            continue
                        image_path.write_bytes(image_bytes)
                        try:
                            ocr_text = self.ocr_client.extract_text(str(image_path)).strip()
                            ocr_cache.write_text(ocr_text, encoding="utf-8")
                        except Exception:  # noqa: BLE001
                            ocr_text = ""
                    page_payload.image_ids.append(image_id)
                    if ocr_text:
                        page_payload.ocr_texts.append(ocr_text)

                    images.append(
                        ImageAsset(
                            image_id=image_id,
                            book_id=book_id,
                            page_num=page_idx,
                            path=str(image_path),
                            ocr_text=ocr_text,
                            rune_density=rune_density(ocr_text),
                        )
                    )

                pages.append(page_payload)

        return BookArtifact(
            book_id=book_id,
            title=title,
            source_path=str(pdf_path),
            pages=pages,
            images=images,
        )
