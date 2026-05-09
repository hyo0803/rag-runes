#!/usr/bin/env bash
# Upload a PDF and show a live progress bar.
#
# Usage:
#   ./scripts/ingest.sh <path-to-pdf> [--force] [server-url]
#
# Examples:
#   ./scripts/ingest.sh books/003_Кызласов.pdf
#   ./scripts/ingest.sh books/003_Кызласов.pdf --force
#   ./scripts/ingest.sh books/003_Кызласов.pdf http://localhost:8000
#   ./scripts/ingest.sh books/003_Кызласов.pdf --force http://localhost:8000

set -euo pipefail

FILE="${1:-}"
FORCE=false
HOST="http://localhost:8000"

# Parse optional flags after the file argument
shift || true
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=true ;;
        http://*|https://*) HOST="$arg" ;;
    esac
done

if [[ -z "$FILE" ]]; then
    echo "Использование: $0 <путь-к-pdf> [--force] [адрес-сервера]"
    exit 1
fi

if [[ ! -f "$FILE" ]]; then
    echo "Файл не найден: $FILE"
    exit 1
fi

RESULT_FILE=$(mktemp)
STATUS_FILE=$(mktemp)
trap 'rm -f "$RESULT_FILE" "$STATUS_FILE"' EXIT

echo "Загрузка: $(basename "$FILE")"
echo ""

# Run the upload in the background; capture response to file
if [[ "$FORCE" == "true" ]]; then
    curl -s -X POST -F "file=@${FILE}" -F "force=true" "${HOST}/books/upload-ingest" > "$RESULT_FILE" &
else
    curl -s -X POST -F "file=@${FILE}" "${HOST}/books/upload-ingest" > "$RESULT_FILE" &
fi
CURL_PID=$!

# Poll /books/ingest-status while upload/ingest is running
while kill -0 "$CURL_PID" 2>/dev/null; do
    # Write status JSON to a temp file — avoids bash heredoc substitution issues
    curl -s --max-time 3 "${HOST}/books/ingest-status" > "$STATUS_FILE" 2>/dev/null \
        || echo '{}' > "$STATUS_FILE"

    python3 - "$STATUS_FILE" <<'PYEOF'
import json, sys

try:
    d = json.load(open(sys.argv[1]))
except Exception:
    d = {}

stage    = d.get("stage", "")
cur_p    = d.get("current_page", 0)
tot_p    = d.get("total_pages", 0)
cur_s    = d.get("current_section", 0)
tot_s    = d.get("total_sections", 0)
filename = d.get("filename", "")

def bar(current, total, width=28):
    filled = int(current / total * width) if total else 0
    return "█" * filled + "░" * (width - filled)

if not stage or stage == "idle":
    line = "  ⏳ ожидание сервера..."
elif stage == "ocr" and tot_p > 0:
    pct = int(cur_p / tot_p * 100)
    line = f"  [{bar(cur_p, tot_p)}] {pct:3d}%  стр. {cur_p}/{tot_p}  —  OCR страниц"
elif stage == "ocr":
    line = f"  ⚙️  OCR страниц  ({filename})"
elif stage == "building" and tot_s > 0:
    pct = int(cur_s / tot_s * 100)
    line = f"  [{bar(cur_s, tot_s)}] {pct:3d}%  секц. {cur_s}/{tot_s}  —  построение дерева"
elif stage == "building":
    line = f"  ⚙️  построение дерева  ({filename})"
else:
    labels = {"embedding": "векторизация", "saving": "сохранение индекса"}
    label = labels.get(stage, stage)
    line = f"  ⚙️  {label}  ({filename})"

print(f"\r{line:<72}", end="", flush=True)
PYEOF

    sleep 1
done

echo ""
echo ""

# Display result
if [[ -s "$RESULT_FILE" ]]; then
    python3 - "$RESULT_FILE" <<'PYEOF'
import json, sys

try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print(open(sys.argv[1]).read())
    sys.exit(0)

if "detail" in d:
    print(f"Ошибка: {d['detail']}")
elif d.get("status") == "skipped":
    reason = d.get("reason", "уже проиндексирована")
    print(f"⏭  Пропущено — {reason}")
    print(f"  book_id:     {d.get('book_id', '—')}")
    print(f"  Всего узлов: {d.get('total_nodes', '—')}")
    print(f"  Подсказка:   повторный инжест: ./scripts/ingest.sh <файл> --force")
elif d.get("status") == "ok":
    print(f"✓ Готово!")
    print(f"  book_id:     {d.get('book_id', '—')}")
    print(f"  Страниц:     {d.get('pages', '—')}")
    print(f"  Изображений: {d.get('images', '—')}")
    print(f"  Узлов книги: {d.get('book_nodes', '—')}")
    print(f"  Всего узлов: {d.get('total_nodes', '—')}")
else:
    print(json.dumps(d, ensure_ascii=False, indent=2))
PYEOF
else
    echo "Сервер не ответил."
fi
