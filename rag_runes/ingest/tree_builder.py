from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from rag_runes.ingest.semantic_segmenter import SemanticSegmenter
from rag_runes.schema import BookArtifact, DocNode
from rag_runes.text_utils import normalize_whitespace, rune_density, split_text, tokenize

NUMBERED_RE = re.compile(r"^(\d+(?:\.\d+){0,3})[\.\)]?\s+(.+)$")
ROMAN_RE = re.compile(r"^(?:[IVXLCM]{1,8})[\.\)]?\s+(.+)$")

# Force-flush a section at a page boundary if accumulated text exceeds this.
# Prevents single massive sections from hitting the segmenter input limit.
_MAX_SECTION_CHARS = 8000


@dataclass(slots=True)
class _SectionBuffer:
    title: str
    parent_id: str
    page_from: int
    page_to: int
    lines: list[str] = field(default_factory=list)
    image_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _ChunkMetrics:
    token_count: int
    alpha_char_count: int
    char_count: int
    has_markers: bool
    quality: float
    keep: bool


@dataclass(slots=True)
class _SectionSpec:
    """Carries everything needed to create chunk/image nodes after concurrent segmentation."""
    section_id: str
    title: str
    text: str
    page_from: int
    page_to: int
    image_ids: list[str]
    merged_rune_density: float


def detect_heading(line: str) -> tuple[int, str] | None:
    stripped = normalize_whitespace(line)
    if len(stripped) < 3:
        return None

    numbered = NUMBERED_RE.match(stripped)
    if numbered:
        prefix, title = numbered.groups()
        level = min(prefix.count(".") + 1, 3)
        return level, title.strip()

    roman = ROMAN_RE.match(stripped)
    if roman and len(stripped.split()) <= 10:
        return 1, stripped

    words = stripped.split()
    if len(words) > 14 or len(stripped) > 100:
        return None
    if stripped.endswith((".", "!", "?")):
        return None

    alphabetic = [ch for ch in stripped if ch.isalpha()]
    if not alphabetic:
        return None
    upper_ratio = sum(1 for ch in alphabetic if ch.isupper()) / len(alphabetic)
    title_case_ratio = sum(1 for word in words if word[:1].isupper()) / len(words)

    if upper_ratio > 0.72:
        return 1, stripped
    if title_case_ratio > 0.8:
        return 2, stripped
    return None


class TreeBuilder:
    def __init__(
        self,
        chunk_size: int = 1200,
        chunk_overlap: int = 180,
        segmenter: SemanticSegmenter | None = None,
        max_workers: int = 4,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if segmenter is None:
            raise ValueError("Segmenter is required in strict mode.")
        self.segmenter = segmenter
        self.max_workers = max_workers

    def _chunk_metrics(self, chunk_text: str) -> _ChunkMetrics:
        normalized = normalize_whitespace(chunk_text)
        token_count = len(tokenize(normalized))
        alpha_char_count = sum(1 for ch in normalized if ch.isalpha())
        char_count = len(normalized)
        has_markers = ("[OCR]" in chunk_text) or ("[IMAGE " in chunk_text)

        informative = (
            token_count >= 4
            or alpha_char_count >= 18
            or char_count >= 42
            or has_markers
        )
        keep = informative and char_count >= 2

        base_quality = (
            min(1.0, token_count / 28.0) * 0.5
            + min(1.0, alpha_char_count / 120.0) * 0.4
            + (0.1 if has_markers else 0.0)
        )
        quality = max(0.0, min(1.0, base_quality))
        if not keep:
            quality = 0.0
        return _ChunkMetrics(
            token_count=token_count,
            alpha_char_count=alpha_char_count,
            char_count=char_count,
            has_markers=has_markers,
            quality=quality,
            keep=keep,
        )

    def _count_sections(self, artifact: BookArtifact) -> int:
        """Quick pre-scan to estimate total flush_section() calls (used for progress bar)."""
        count = 0
        for page in artifact.pages:
            for line in page.text.splitlines():
                if line.strip() and detect_heading(line):
                    count += 1
        return count + 1  # +1 for the final flush

    def _segment(self, spec: _SectionSpec) -> list[str]:
        """Run segmenter for one section; falls back to simple split on any error."""
        try:
            return self.segmenter.split(
                text=spec.text,
                section_title=spec.title,
                max_chars=self.chunk_size,
                overlap=self.chunk_overlap,
            )
        except Exception:  # noqa: BLE001
            return split_text(spec.text, max_chars=self.chunk_size, overlap=self.chunk_overlap)

    def build(
        self,
        artifact: BookArtifact,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[DocNode]:
        nodes: list[DocNode] = []
        id_counters = {"chapter": 0, "section": 0, "chunk": 0, "image": 0}
        image_by_id = {img.image_id: img for img in artifact.images}
        chapter_lookup: dict[str, DocNode] = {}
        section_specs: list[_SectionSpec] = []

        def make_id(level: str) -> str:
            id_counters[level] += 1
            return f"{artifact.book_id}:{level}:{id_counters[level]}"

        book_node_id = f"{artifact.book_id}:book"
        nodes.append(DocNode(
            node_id=book_node_id,
            book_id=artifact.book_id,
            parent_id=None,
            level="book",
            title=artifact.title,
            text="",
            page_from=1,
            page_to=max((p.page_num for p in artifact.pages), default=1),
        ))

        chapter_id = make_id("chapter")
        chapter_node = DocNode(
            node_id=chapter_id,
            book_id=artifact.book_id,
            parent_id=book_node_id,
            level="chapter",
            title="Введение",
            text="",
            page_from=1,
            page_to=1,
        )
        chapter_lookup[chapter_id] = chapter_node
        nodes.append(chapter_node)

        section_buffer: _SectionBuffer | None = None

        def ensure_section(page_num: int) -> _SectionBuffer:
            nonlocal section_buffer
            if section_buffer is None:
                section_buffer = _SectionBuffer(
                    title=f"Секция стр. {page_num}",
                    parent_id=chapter_id,
                    page_from=page_num,
                    page_to=page_num,
                )
            return section_buffer

        def flush_section() -> None:
            nonlocal section_buffer
            if section_buffer is None:
                return

            unique_images = sorted(set(section_buffer.image_ids))
            base_lines = [normalize_whitespace(l) for l in section_buffer.lines if normalize_whitespace(l)]

            image_lines: list[str] = []
            for image_id in unique_images:
                image = image_by_id.get(image_id)
                if image is None:
                    continue
                ocr_line = normalize_whitespace(image.ocr_text)
                image_lines.append(f"[IMAGE {image_id}] {ocr_line}".strip())

            text = "\n".join(line for line in base_lines + image_lines if line).strip()
            image_signal = max(
                (image_by_id[iid].rune_density for iid in unique_images if iid in image_by_id),
                default=0.0,
            )
            merged_rd = max(image_signal, rune_density(text))

            if not text and not unique_images:
                section_buffer = None
                return

            section_id = make_id("section")
            nodes.append(DocNode(
                node_id=section_id,
                book_id=artifact.book_id,
                parent_id=section_buffer.parent_id,
                level="section",
                title=section_buffer.title,
                text=text,
                page_from=section_buffer.page_from,
                page_to=section_buffer.page_to,
                image_ids=unique_images,
                metadata={"rune_density": merged_rd, "image_count": len(unique_images)},
            ))

            # Defer chunk/image node creation — segmentation runs concurrently in pass 2
            section_specs.append(_SectionSpec(
                section_id=section_id,
                title=section_buffer.title,
                text=text,
                page_from=section_buffer.page_from,
                page_to=section_buffer.page_to,
                image_ids=unique_images,
                merged_rune_density=merged_rd,
            ))

            section_buffer = None

        # ── Pass 1: structural scan (fast, no I/O) ────────────────────────────
        for page in artifact.pages:
            chapter_lookup[chapter_id].page_to = max(chapter_lookup[chapter_id].page_to, page.page_num)

            page_images = list(page.image_ids)
            attached_images = False
            page_lines = [line for line in page.text.splitlines() if line.strip()]

            for line in page_lines:
                heading = detect_heading(line)
                if heading:
                    level, title = heading
                    if level == 1:
                        flush_section()
                        chapter_id = make_id("chapter")
                        ch = DocNode(
                            node_id=chapter_id,
                            book_id=artifact.book_id,
                            parent_id=book_node_id,
                            level="chapter",
                            title=title,
                            text="",
                            page_from=page.page_num,
                            page_to=page.page_num,
                        )
                        chapter_lookup[chapter_id] = ch
                        nodes.append(ch)
                        continue

                    flush_section()
                    section_buffer = _SectionBuffer(
                        title=title,
                        parent_id=chapter_id,
                        page_from=page.page_num,
                        page_to=page.page_num,
                    )
                    if page_images:
                        section_buffer.image_ids.extend(page_images)
                        attached_images = True
                    continue

                target = ensure_section(page.page_num)
                target.page_to = page.page_num
                if page_images and not attached_images:
                    target.image_ids.extend(page_images)
                    attached_images = True
                target.lines.append(normalize_whitespace(line))

            for ocr_text in page.ocr_texts:
                cleaned = normalize_whitespace(ocr_text)
                if not cleaned:
                    continue
                target = ensure_section(page.page_num)
                target.page_to = page.page_num
                if page_images and not attached_images:
                    target.image_ids.extend(page_images)
                    attached_images = True
                target.lines.append(f"[OCR] {cleaned}")

            if page_images and not attached_images:
                target = ensure_section(page.page_num)
                target.page_to = page.page_num
                target.image_ids.extend(page_images)

            # Auto-flush at page boundary when section grows too large
            if section_buffer is not None:
                section_len = sum(len(l) for l in section_buffer.lines)
                if section_len > _MAX_SECTION_CHARS:
                    flush_section()

        flush_section()

        # ── Pass 2: concurrent segmentation ───────────────────────────────────
        total = len(section_specs)
        chunks_per_section: list[list[str]] = [[] for _ in range(total)]

        if total > 0:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(self._segment, spec): i
                    for i, spec in enumerate(section_specs)
                }
                done = 0
                for future in as_completed(futures):
                    idx = futures[future]
                    chunks_per_section[idx] = future.result()
                    done += 1
                    if progress_callback is not None:
                        progress_callback(done, total)

        # ── Pass 3: assemble chunk and image nodes ─────────────────────────────
        for spec, chunks in zip(section_specs, chunks_per_section):
            kept = [(c, self._chunk_metrics(c)) for c in chunks]
            kept = [(c, m) for c, m in kept if m.keep]

            for chunk_idx, (chunk_text, metrics) in enumerate(kept, start=1):
                nodes.append(DocNode(
                    node_id=make_id("chunk"),
                    book_id=artifact.book_id,
                    parent_id=spec.section_id,
                    level="chunk",
                    title=f"{spec.title} / chunk {chunk_idx}",
                    text=chunk_text,
                    page_from=spec.page_from,
                    page_to=spec.page_to,
                    image_ids=spec.image_ids,
                    metadata={
                        "rune_density": max(spec.merged_rune_density, rune_density(chunk_text)),
                        "chunk_index": chunk_idx,
                        "token_count": metrics.token_count,
                        "alpha_char_count": metrics.alpha_char_count,
                        "char_count": metrics.char_count,
                        "chunk_quality": metrics.quality,
                    },
                ))

            for image_idx, image_id in enumerate(spec.image_ids, start=1):
                image = image_by_id.get(image_id)
                if image is None:
                    continue
                ocr_text = normalize_whitespace(image.ocr_text)
                image_text = (
                    f"[IMAGE {image_id}] {ocr_text}"
                    if ocr_text
                    else f"[IMAGE {image_id}] Изображение без OCR текста"
                )
                nodes.append(DocNode(
                    node_id=make_id("image"),
                    book_id=artifact.book_id,
                    parent_id=spec.section_id,
                    level="image",
                    title=f"{spec.title} / image {image_idx}",
                    text=image_text,
                    page_from=image.page_num,
                    page_to=image.page_num,
                    image_ids=[image_id],
                    metadata={
                        "rune_density": float(image.rune_density),
                        "image_path": image.path,
                        "image_id": image.image_id,
                        "modality": "image",
                        "image_quality": 0.35 if ocr_text else 0.2,
                    },
                ))

        return nodes
