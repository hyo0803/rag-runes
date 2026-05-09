# Исправление: сбой OCR на больших изображениях и прогресс-бар загрузки

## Контекст

При загрузке книги `003_Кызласов` сервер падал с ошибкой на странице 41:

```
GLM-OCR request failed for 'data/index/images/003/003-p41-i1.png':
500 Server Error: Internal Server Error
for url: http://127.0.0.1:11434/v1/chat/completions
```

Дополнительно: пользователь не мог понять, выполняется ли загрузка — `curl` молчит до самого конца.

---

## Проблема 1 — Ollama 500 на больших изображениях

**Файл:** `rag_runes/ingest/pdf_ingestor.py`

### Что происходило

PyMuPDF извлекает изображения из PDF в их **нативном разрешении** — именно в том, в котором они встроены. Академические PDF-сканы нередко содержат постраничные изображения 2000–5000 пикселей по длинной стороне.

`_extract_image_as_png()` сохранял такое изображение как есть, и `glm_ocr.py` отправлял его в Ollama в виде data URL:

```
data:image/png;base64,<base64-строка размером 30–60 МБ>
```

Ollama не мог обработать такой объём данных в контексте vision-модели и возвращал HTTP 500. Поскольку исключение из `ocr_client.extract_text()` нигде не перехватывалось, весь инжест книги завершался с ошибкой — даже если плохой оказывалась только одна картинка из трёхсот.

### Решение

В `_extract_image_as_png()` добавлены два фильтра:

**Максимальный размер (downscale)**

```python
_MAX_OCR_DIM = 1600  # px

long_side = max(pix.width, pix.height)
if long_side > _MAX_OCR_DIM:
    pix.shrink(math.ceil(long_side / _MAX_OCR_DIM))
```

`Pixmap.shrink(n)` — встроенный метод PyMuPDF, делит обе стороны на `n` in-place. Для OCR достаточно 1600px: текст читаем, объём данных управляем (~3–5 МБ base64).

**Минимальный размер (skip)**

```python
_MIN_IMG_DIM = 32  # px

if pix.width < _MIN_IMG_DIM or pix.height < _MIN_IMG_DIM:
    return None
```

Изображения меньше 32px — декоративные рамки, разделители, однопиксельные линии. Отправлять их в OCR бессмысленно.

**Изоляция ошибок OCR**

```python
try:
    ocr_text = self.ocr_client.extract_text(str(image_path)).strip()
except Exception:
    ocr_text = ""
```

Если OCR всё равно упадёт (тайм-аут, нестандартный контент), изображение сохраняется без текста, инжест книги продолжается.

```
До:  изображение 3200×4500px → base64 ~55 МБ → Ollama 500 → инжест падает
После: изображение 3200×4500px → shrink(3) → 1067×1500px → base64 ~6 МБ → Ollama OK
       ошибка OCR на одной картинке → ocr_text="" → инжест продолжается
```

---

## Проблема 2 — Низкое качество части изображений

Это не баг кода. Качество изображений в `data/index/images/` полностью определяется исходным PDF:

- Академические издания часто содержат **сканы низкого DPI** (72–150 dpi) или тяжело сжатые JPEG
- Маленькие иллюстрации (рисунки рун, схемы) могут быть изначально 80–150px
- Информация, потерянная при JPEG-сжатии в PDF, не восстанавливается при извлечении

Мы извлекаем изображения в том качестве, в котором они хранятся в PDF — улучшить само изображение без внешних инструментов (super-resolution, деноизинг) невозможно. Фильтр `_MIN_IMG_DIM = 32` исключает совсем крошечные изображения из OCR, но не улучшает качество остальных.

---

## Проблема 3 — Нет обратной связи при загрузке

**Файлы:** `rag_runes/ingest/pdf_ingestor.py`, `rag_runes/api/service.py`, `rag_runes/api/app.py`, `scripts/ingest.sh`

### Что происходило

`curl -X POST ... /books/upload-ingest` молчит всё время инжеста (минуты), пока сервер обрабатывает PDF. Пользователь не знает, работает ли система или зависла.

### Решение

Добавлен механизм отслеживания прогресса в три слоя:

**Колбэк в инжесторе** (`pdf_ingestor.py`)

```python
def ingest(self, pdf_path, image_out_dir, progress_callback=None):
    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)
        for page_idx, page in enumerate(doc, start=1):
            if progress_callback is not None:
                progress_callback(page_idx, total_pages)
```

**Прогресс-стейт в сервисе** (`service.py`)

```python
self._progress = {"stage": "idle", "filename": "", "current_page": 0, "total_pages": 0}
```

Обновляется на каждом этапе пайплайна:

| Этап | stage |
|------|-------|
| OCR страниц | `"ocr"` |
| Построение дерева | `"building"` |
| Векторизация | `"embedding"` |
| Запись на диск | `"saving"` |
| Завершено | `"idle"` |

**Эндпоинт** (`app.py`)

```
GET /books/ingest-status
→ {"stage": "ocr", "filename": "003_Кызласов.pdf", "current_page": 87, "total_pages": 347}
```

**Скрипт с прогресс-баром** (`scripts/ingest.sh`)

Запускает загрузку в фоне, каждую секунду опрашивает `/books/ingest-status` и рисует бар в терминале:

```
Загрузка: 003_Кызласов.pdf

  [████████████░░░░░░░░░░░░░░░░░░]  40%  стр. 139/347  —  OCR страниц
```

Использование:
```bash
./scripts/ingest.sh books/003_Кызласов.pdf
```

---

## Итог

| # | Проблема | Файл | Эффект |
|---|----------|------|--------|
| 1 | Ollama 500 на больших изображениях | `pdf_ingestor.py` | Downscale до 1600px, skip < 32px |
| 2 | Ошибка OCR убивает весь инжест | `pdf_ingestor.py` | try/except → ocr_text="" → продолжение |
| 3 | Нет прогресса при загрузке | `pdf_ingestor.py`, `service.py`, `app.py`, `scripts/ingest.sh` | Прогресс-бар в терминале |
