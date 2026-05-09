# rag-runes

Мультимодальный Tree-RAG API для исследования рунических письменностей Евразии.
Принимает русскоязычные академические PDF, извлекает текст и изображения (с OCR),
строит иерархическое дерево документа и отвечает на вопросы с точными ссылками
на страницы. Включает Streamlit-интерфейс чата с памятью сессии.

## Что делает система

- Извлекает текст из PDF через PyMuPDF, склеивает переносы слов, корректно
  разбивает на предложения с учётом русских аббревиатур
- Распознаёт изображения (рунические надписи, схемы, карты) через GLM-OCR
- Строит дерево `book → chapter → section → (chunk | image)`
- Индексирует чанки гибридным поиском: dense (SentenceTransformers) + BM25 +
  rune boost для запросов с рунами
- Ранжирует результаты CrossEncoder-реранкером
- Генерирует ответ с цитатами страниц `[p.X-Y]` через облачную LLM
- Поддерживает контекст сессии: каждый вопрос знает о предыдущих обменах

## Структура данных

```
data/
  index/          ← индекс (nodes.jsonl, vectors.npy, bm25, meta)
  images/         ← PNG-изображения из PDF + .ocr.txt кеш

books/            ← загруженные PDF-файлы
```

> `data/images/` намеренно вынесен за пределы `data/index/` — при обновлении
> индекса через атомарный swap изображения не удаляются.

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python server.py
```

Сервер поднимается на `http://0.0.0.0:8000`.

Конфигурация загружается из:
- `config/settings.toml` — параметры, модели, endpoint'ы
- `.env` — ключи API и env-overrides (в `.gitignore`, не пушится)

Модели по умолчанию:
- `glm-ocr:q8_0` — локальный OCR изображений через Ollama
- `minimax-m2.5:cloud` — облачная LLM для сегментации и генерации ответов
- endpoint: `http://127.0.0.1:11434/v1/chat/completions`

### Streamlit-интерфейс (второй терминал)

```bash
pip install streamlit
streamlit run scripts/chat_app.py
```

Открывается на `http://localhost:8501`. Показывает ответ, источники с оценками
и найденные изображения. Помнит историю разговора в рамках сессии.

## Загрузка книг

### Одна книга с прогресс-баром

```bash
./scripts/ingest.sh books/003_Кызласов.pdf
```

Показывает прогресс OCR и построения дерева в реальном времени. Если книга уже
проиндексирована — мгновенно возвращает `skipped` без повторной обработки.

```bash
./scripts/ingest.sh books/003_Кызласов.pdf --force   # принудительный переиндекс
```

### Несколько книг одним запросом

```bash
curl -X POST http://localhost:8000/books/batch-ingest \
  -F "files=@books/001_Proposal.pdf" \
  -F "files=@books/002_Васильев.pdf" \
  -F "files=@books/003_Кызласов.pdf"
```

До 10 файлов за раз. Индекс обновляется один раз в конце — один `encode()`-проход
на весь батч. Ошибка на одном файле не прерывает остальные.

## API

### GET /health

```bash
curl http://localhost:8000/health
```

Возвращает состояние индекса, количество книг, узлов, список ошибок инициализации.

### GET /books/ingest-status

```bash
curl http://localhost:8000/books/ingest-status
```

Текущий прогресс инжеста: стадия (`ocr` / `building` / `embedding` / `saving`),
номер текущей страницы или секции и итоговые числа.

### POST /books/upload-ingest

```bash
curl -X POST \
  -F "file=@books/003_Кызласов.pdf" \
  http://localhost:8000/books/upload-ingest

# Принудительный переиндекс уже загруженной книги:
curl -X POST \
  -F "file=@books/003_Кызласов.pdf" \
  -F "force=true" \
  http://localhost:8000/books/upload-ingest
```

Ответ: `status: "ok"` с числом страниц, изображений и узлов, или `status: "skipped"`
если книга уже в индексе.

### POST /books/batch-ingest

```bash
curl -X POST \
  -F "files=@books/001.pdf" \
  -F "files=@books/002.pdf" \
  http://localhost:8000/books/batch-ingest
```

Возвращает список результатов по каждому файлу (`ok` / `skipped` / `error`).

### POST /query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Что такое енисейские рунические надписи?",
    "top_k": 8,
    "branch_factor": 4
  }'
```

С историей сессии (для уточняющих вопросов):

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "А как это связано с орхонскими памятниками?",
    "top_k": 8,
    "history": [
      {"role": "user",      "content": "Что такое енисейские рунические надписи?"},
      {"role": "assistant", "content": "Енисейские надписи... [p.12-14]"}
    ]
  }'
```

Ответ содержит:
- `answer` — итоговый ответ с ссылками `[p.X-Y]`
- `context_hits` — найденные фрагменты с `level`, `path`, `score`, `image_path`
- `reading_pages` — список страниц для самостоятельного чтения

## Архитектура

```
rag_runes/
  api/
    app.py               ← FastAPI роуты
    service.py           ← RagPipelineService — оркестрация пайплайна
    config.py            ← AppConfig — все настройки с env-переопределениями
  ingest/
    pdf_ingestor.py      ← извлечение текста и изображений из PDF
    tree_builder.py      ← построение дерева (3 прохода + параллельная сегментация)
    semantic_segmenter.py ← LLM-сегментация длинных секций
  ocr/
    glm_ocr.py           ← GLM-OCR клиент (vision LLM)
  index/
    hybrid_index.py      ← dense + BM25 индекс, инкрементальный add_nodes(), атомарный save()
    embeddings.py        ← SentenceTransformers обёртка
  retrieval/
    tree_search.py       ← иерархический поиск по дереву
    reranker.py          ← CrossEncoder с кешем загруженных моделей
  generation/
    answer_builder.py    ← LLM-генерация ответа с историей сессии и цитатами страниц
  schema.py              ← PageContent, ImageAsset, BookArtifact, DocNode
  text_utils.py          ← токенизация, chunking, определение рун

scripts/
  ingest.sh              ← загрузка с прогресс-баром и флагом --force
  chat_app.py            ← Streamlit UI

docs/                    ← документация по изменениям проекта
  project-changelog.md  ← полная история изменений по блокам
  chunking-fixes.md     ← исправления качества чанков (переносы, аббревиатуры)
  optimization-batch1.md ← оптимизация памяти и запросов
  optimization-batch2-upload.md ← add_nodes, batch-ingest, атомарный save
  fix-ocr-image-format.md ← JPEG2000 → PNG конвертация
  fix-ocr-image-size.md  ← downscale изображений + прогресс-бар
  fix-ocr-page-scan-filter.md ← фильтр фоновых сканов гибридных PDF
  optimization-batch3-ingest-speed.md ← параллельная сегментация, OCR-кеш
  optimization-batch4-skip-indexed.md ← пропуск уже проиндексированных книг
  feature-chat-app.md   ← Streamlit UI + контекст сессии

server.py                ← точка входа, запускает uvicorn
config/
  settings.toml          ← активная конфигурация
```

### Как работает инжест

```
PDF
 │
 ├─► page.get_text()       → строки текста (dehyphenation, нормализация)
 └─► page.get_images()     → фильтр page-scan → _extract_image_as_png()
                             → downscale → GLM-OCR → .ocr.txt кеш
 │
 ▼
BookArtifact (страницы + изображения)
 │
 ▼
TreeBuilder.build()
  Проход 1: структурный скан     → _SectionSpec[]
  Проход 2: ThreadPoolExecutor   → segmenter.split() × N параллельно
  Проход 3: сборка DocNode[]
 │
 ▼
HybridTreeIndex
  add_nodes()  ← только новые узлы, без пересчёта существующих
  save()       ← атомарный swap через .tmp директорию
```

### Как работает запрос

```
question + history
 │
 ├─► embedder.encode(question)       ← один раз за запрос
 ├─► TreeSearcher.retrieve()         ← иерархический dense + BM25 поиск
 ├─► CrossEncoder.rerank()
 └─► AnswerBuilder.build(hits, history)
       └─► LLM: [system] + [history] + [вопрос + CTX-блоки]
 │
 ▼
answer + context_hits + reading_pages
```
