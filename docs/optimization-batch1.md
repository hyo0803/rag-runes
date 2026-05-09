# Оптимизация производительности — Батч 1

Пять проблем в четырёх файлах. Две из них приводили к потере данных или краху
производительности, остальные — к лишним вычислениям при каждом запросе.

---

## C1 — Коллизия `book_id` для кириллических файлов

**Файл:** `rag_runes/text_utils.py`, функция `slugify()`

### Проблема

`book_id` каждой книги строится из имени PDF-файла через `slugify()`. Функция
переводит строку в ASCII, отбрасывая все не-ASCII символы, в том числе кириллицу.

Для полностью кириллического имени файла (`"Кызласов_Рунические_письменности"`)
после отбрасывания не оставалось ничего, и функция возвращала заглушку `"book"`.
То же самое происходило с любым другим русскоязычным файлом.

**Последствие:** при загрузке второй книги с русским названием строка
`merged_nodes = [n for n in old_nodes if n.book_id != artifact.book_id]`
в `service.py` удаляла из индекса **все** уже загруженные русские книги, потому
что у них был тот же `book_id = "book"`. Первая книга молча исчезала из индекса.

```
"Кызласов..."   →  slugify  →  ""   →  "book"   ← коллизия
"Васильев..."   →  slugify  →  ""   →  "book"   ← коллизия
"001_Proposal"  →  slugify  →  "001-proposal-..."  ← нормально
```

### Решение

Если после ASCII-нормализации результат короче трёх символов — добавляется
детерминированный суффикс: 4-байтовый blake2b-хэш оригинальной строки.

```
"Кызласов..."  →  ""   →  len < 3  →  "book-40351f03"
"Васильев..."  →  ""   →  len < 3  →  "book-db4c77c1"
"002_Васильев" →  "002" →  len == 3 →  "002"  (хэш не нужен)
```

Хэш детерминирован: один и тот же файл всегда получает один и тот же `book_id`.
Коллизия между двумя разными файлами при 4 байтах (~4 млрд значений) практически
исключена для любого реального корпуса.

---

## C2 — Загрузка модели реранкера при каждом запросе

**Файл:** `rag_runes/api/service.py`, метод `query()`

### Проблема

API позволяет передать имя реранкера прямо в теле запроса (`"reranker": "..."`).
При этом в коде вызывался `create_reranker(reranker_name)` — он создавал новый
экземпляр `CrossEncoderReranker`, внутри которого `CrossEncoder(model_name)`
загружал модель с диска.

Это означало: **одна загрузка модели на каждый запрос** при любом нестандартном
реранкере. CrossEncoder весит сотни мегабайт, загрузка занимает секунды.

```python
# Было — на каждый query:
reranker = create_reranker(reranker_name)   # ← полная загрузка модели
```

### Решение

В `RagPipelineService` добавлен словарь `_reranker_cache: dict[str, Reranker]`
и вспомогательный метод `_get_reranker()`. При первом обращении к имени модели
она загружается и сохраняется в кэш. Все последующие запросы получают уже
готовый объект.

```python
# Стало:
def _get_reranker(self, reranker_name: str | None) -> Reranker:
    name = (reranker_name or "").strip()
    if not name:
        return self.default_reranker      # уже загружен при старте
    if name not in self._reranker_cache:
        self._reranker_cache[name] = create_reranker(name)   # только один раз
    return self._reranker_cache[name]
```

---

## H1 — Эмбеддинг запроса вычислялся 3–5 раз за один запрос

**Файлы:** `rag_runes/index/hybrid_index.py`, `rag_runes/retrieval/tree_search.py`

### Проблема

Иерархический поиск в `TreeSearcher.retrieve()` работает в три-четыре уровня:
главы → секции → листья → (опциональный глобальный fallback). На каждом уровне
вызывается `hybrid_rank()`, а внутри него:

```python
query_vector = self.embedder.encode([query])[0]   # ← SentenceTransformer forward pass
```

Один и тот же текст запроса прогонялся через SentenceTransformer **3–5 раз**
подряд в рамках одного API-запроса. Каждый проход занимал столько же времени,
сколько и первый — кэша не было.

### Решение

В `hybrid_rank()` добавлен необязательный параметр `query_vector: np.ndarray | None`.
Если вектор передан снаружи — вызов `encode()` пропускается.

В `retrieve()` вектор теперь вычисляется **один раз** в самом начале и
передаётся во все последующие вызовы:

```python
def retrieve(self, query, top_k, branch_factor):
    query_vector = self.index.embedder.encode([query])[0]   # ← один раз

    ranked_chapters = self.index.hybrid_rank(..., query_vector=query_vector)
    ranked_sections = self.index.hybrid_rank(..., query_vector=query_vector)
    ranked_leafs    = self.index.hybrid_rank(..., query_vector=query_vector)
    # fallback:
    expanded        = self.index.hybrid_rank(..., query_vector=query_vector)
```

Итог: **с 3–5 проходов через модель до 1** за каждый API-запрос.

---

## M1+M2 — Линейный перебор всех узлов при каждом запросе

**Файлы:** `rag_runes/index/hybrid_index.py`, `rag_runes/retrieval/tree_search.py`

### Проблема

В `retrieve()` дважды выполнялся полный перебор списка `self.index.nodes`:

```python
# M1 — начало каждого запроса:
book_ids = [node.node_id for node in self.index.nodes if node.level == "book"]

# M2 — fallback при нехватке результатов:
global_leafs = [
    node.node_id for node in self.index.nodes
    if node.level in {"chunk", "image"}
]
```

Размер `self.index.nodes` включает все уровни дерева (book, chapter, section,
chunk, image). Для трёх книг это тысячи узлов. Оба списка не менялись между
запросами, но пересчитывались каждый раз заново.

### Решение

В `HybridTreeIndex.__init__()` оба списка теперь вычисляются один раз при
построении или загрузке индекса и сохраняются как атрибуты:

```python
self.book_node_ids: list[str] = [
    node.node_id for node in nodes if node.level == "book"
]
self.leaf_node_ids: list[str] = [
    node.node_id for node in nodes if node.level in {"chunk", "image"}
]
```

В `retrieve()` перебор заменён прямым обращением:

```python
book_ids     = self.index.book_node_ids   # O(1)
leaf_candidates = self.index.leaf_node_ids  # O(1)
```

Поскольку `load()` и `build()` оба вызывают `__init__()`, атрибуты заполняются
автоматически как при загрузке индекса с диска, так и при построении нового.

---

## Итог

| # | Проблема | Файл | Тип |
|---|----------|------|-----|
| C1 | `book_id = "book"` для всех кириллических файлов — потеря данных | `text_utils.py` | Критическая ошибка |
| C2 | Загрузка CrossEncoder при каждом запросе | `service.py` | Критическая производительность |
| H1 | 3–5 проходов SentenceTransformer на один запрос | `hybrid_index.py`, `tree_search.py` | Высокая нагрузка |
| M1 | Перебор всех узлов для поиска book-узлов | `hybrid_index.py`, `tree_search.py` | Лишние вычисления |
| M2 | Перебор всех узлов для поиска leaf-узлов (fallback) | `hybrid_index.py`, `tree_search.py` | Лишние вычисления |
