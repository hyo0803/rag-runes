# Исправление: сбой OCR на изображениях в формате JPEG 2000

## Контекст

При загрузке книги `003` сервер падал с ошибкой:

```
GLM-OCR request failed for 'data/index/images/003/003-p1-i1.jpx':
500 Server Error: Internal Server Error
for url: http://127.0.0.1:11434/v1/chat/completions
```

---

## Проблема

**Файл:** `rag_runes/ingest/pdf_ingestor.py`

PDF-файлы могут хранить изображения в разных форматах: JPEG, PNG, JPEG 2000 (расширение `.jpx`), TIFF и других. PyMuPDF при вызове `page.get_images()` возвращает изображение в его исходном формате — именно в том, в котором оно встроено в PDF.

Старый код сохранял изображение «как есть», сохраняя оригинальное расширение файла:

```python
# Старый код
image_path = image_book_dir / f"{image_id}.jpx"   # ← формат из PDF
image_path.write_bytes(raw_image_bytes)
ocr_text = self.ocr_client.extract_text(str(image_path))
```

В `glm_ocr.py` путь к файлу конвертировался в data URL для отправки в Ollama:

```python
mime, _ = mimetypes.guess_type(image_path)   # для .jpx → возвращает None
mime = mime or "image/png"                   # фолбэк — неправильный MIME-тип
data_url = f"data:{mime};base64,{b64_data}"  # данные JPEG 2000, тип PNG → Ollama 500
```

Цепочка сбоя:

```
PDF содержит JPEG 2000 → сохранён как .jpx → mimetypes возвращает None
→ фолбэк "image/png" → data URL: данные .jpx, тип image/png
→ Ollama получает несогласованный формат → HTTP 500
```

---

## Решение

**Файл:** `rag_runes/ingest/pdf_ingestor.py`

Добавлена функция `_extract_image_as_png()`, которая использует PyMuPDF `Pixmap` для декодирования изображения в любом исходном формате и перекодирования его в PNG:

```python
def _extract_image_as_png(doc: fitz.Document, xref: int) -> bytes | None:
    try:
        pix = fitz.Pixmap(doc, xref)
        if pix.n - pix.alpha > 3:  # CMYK или широкий цветовой охват → RGB
            pix = fitz.Pixmap(fitz.csRGB, pix)
        return pix.tobytes("png")
    except Exception:
        return None
```

Все изображения теперь сохраняются с расширением `.png` независимо от исходного формата в PDF. OCR-клиент всегда получает корректный PNG.

```
До:  PDF → .jpx → mimetypes(None) → "image/png" + данные JPEG 2000 → Ollama 500
После: PDF → Pixmap → .tobytes("png") → .png → корректный data URL → Ollama OK
```

Дополнительно: изображения в цветовом пространстве CMYK или с более чем 3 каналами (без альфа) автоматически конвертируются в RGB перед сохранением — `tobytes("png")` требует RGB или оттенков серого.

---

## Итог

| Аспект | До | После |
|--------|-----|-------|
| Формат файлов | исходный из PDF (`.jpg`, `.jpx`, `.tif`, …) | всегда `.png` |
| Источник MIME | `mimetypes.guess_type` (ненадёжно) | всегда `image/png` (гарантировано) |
| JPEG 2000 (`.jpx`) | Ollama 500 | работает |
| CMYK-изображения | возможные артефакты | конвертируются в RGB |
| Файл изменён | — | `rag_runes/ingest/pdf_ingestor.py` |
