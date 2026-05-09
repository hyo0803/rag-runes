# Интерфейс чата (Streamlit)

## Контекст

До этого взаимодействие с системой было возможно только через `curl` или
`scripts/ingest.sh`. Для удобной работы с корпусом нужен интерфейс, который:
- отображает ответ в читаемом виде с markdown
- показывает фрагменты, по которым строился ответ
- отображает найденные изображения
- помнит историю разговора и учитывает её при генерации следующего ответа

---

## Что реализовано

### `scripts/chat_app.py` — Streamlit-приложение

Запуск на MacBook:
```bash
pip install streamlit   # один раз
streamlit run scripts/chat_app.py
```
Открывается по адресу `http://localhost:8501`.

**Боковая панель:**
- Адрес сервера (по умолчанию `http://localhost:8000`)
- `top_k` — количество извлекаемых фрагментов (3–20)
- `branch_factor` — ширина иерархического поиска (1–10)
- «Историй в контексте» — сколько последних пар вопрос/ответ передавать в LLM (0–6)
- Кнопка «Очистить историю»
- Живой статус индекса: количество книг и узлов

**Область чата:**
- Вопрос пользователя и ответ LLM (markdown)
- Раскрывающийся блок «📎 Источники — N фрагментов»:
  - Каждый текстовый фрагмент: иконка уровня (`📖 chapter`, `📄 section`, `📝 chunk`) + путь-хлебные крошки + диапазон страниц + score + превью текста
  - Найденные изображения: отображаются инлайн из локального пути `image_path`

---

## Контекст сессии

### Как работает

При каждом вопросе приложение отправляет в API поле `history` — список последних
N пар «вопрос / ответ» из текущего сеанса:

```json
{
  "question": "А как это связано с орхонскими надписями?",
  "top_k": 8,
  "history": [
    {"role": "user",      "content": "Что такое тамги?"},
    {"role": "assistant", "content": "Тамги — родовые знаки… [p.12-14]"}
  ]
}
```

**Retrieval** использует только сырой новый вопрос — история не загрязняет
векторный поиск. **Генерация** получает историю как полноценные OpenAI-turn'ы.

### Изменения в бэкенде

**`rag_runes/api/app.py`** — `QueryRequest`:
```python
history: list[dict] = Field(default_factory=list)
```

**`rag_runes/api/service.py`** — `query()`:
```python
def query(self, ..., history: list[dict] | None = None) -> dict:
    ...
    bundle = self.answer_builder.build(question, reranked, history=history)
```

**`rag_runes/generation/answer_builder.py`** — `_llm_answer()`:

История преобразуется в OpenAI-совместимые turn'ы и вставляется между
системным инструктажем и финальным вопросом с контекстом:

```
messages = [
  system_turn,       # инструкция ассистента
  system_ack,        # подтверждение от ассистента
  …prior turns…,     # до 6 предыдущих сообщений (3 обмена)
  current_turn,      # новый вопрос + CTX-блоки
]
```

Retrieval при этом вызывается с чистым `question` — без истории.

---

## Архитектура потока данных

```
Пользователь вводит вопрос
        │
        ▼
  chat_app.py собирает history из st.session_state
        │
        ▼
  POST /query  { question, top_k, branch_factor, history }
        │
        ├─► TreeSearcher.retrieve(question)       ← только новый вопрос
        ├─► Reranker.rerank(question, hits)
        └─► AnswerBuilder.build(question, hits, history)
                    │
                    └─► LLM: [system, ack, prior…, вопрос+контекст]
        │
        ▼
  { answer, context_hits, reading_pages }
        │
        ▼
  chat_app.py рендерит ответ + источники + изображения
  Добавляет в st.session_state.messages для следующего запроса
```

---

## Зависимости

```bash
pip install streamlit requests
```
`streamlit` не входит в основные зависимости проекта — нужен только для UI на
MacBook.
