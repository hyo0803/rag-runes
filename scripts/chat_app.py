"""Streamlit chat interface for rag-runes.

Run on MacBook:
    streamlit run scripts/chat_app.py
"""
from __future__ import annotations

from pathlib import Path

import requests
import streamlit as st

st.set_page_config(
    page_title="rag-runes",
    page_icon="᚛",
    layout="wide",
)

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    # Each entry: {"role": str, "content": str, "hits": list | None}
    st.session_state.messages = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("᚛ rag-runes")
    st.caption("Мультимодальный RAG по рунологическому корпусу")
    st.divider()

    server = st.text_input("Адрес сервера", value="http://localhost:8000")
    top_k = st.slider("Кол-во фрагментов (top_k)", min_value=3, max_value=20, value=8)
    branch_factor = st.slider("branch_factor", min_value=1, max_value=10, value=4)
    max_history = st.slider("Историй в контексте (пар)", min_value=0, max_value=6, value=3)

    st.divider()
    if st.button("🗑 Очистить историю", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # Live server status
    try:
        health = requests.get(f"{server}/health", timeout=2).json()
        ready = health.get("index_ready", False)
        books = health.get("books_on_disk", "?")
        nodes = health.get("total_nodes", "?")
        icon = "🟢" if ready else "🔴"
        st.caption(f"{icon} {books} книг · {nodes} узлов")
    except Exception:
        st.caption("🔴 Сервер недоступен")


# ── Helpers ───────────────────────────────────────────────────────────────────
LEVEL_ICON = {"book": "📚", "chapter": "📖", "section": "📄", "chunk": "📝", "image": "🖼"}


def render_hits(hits: list) -> None:
    if not hits:
        return

    text_hits = [h for h in hits if h.get("level") != "image"]
    image_hits = [h for h in hits if h.get("level") == "image" and h.get("image_path")]

    label = f"📎 Источники — {len(hits)} фрагментов"
    if image_hits:
        label += f", {len(image_hits)} изображений"

    with st.expander(label):
        # Text chunks
        for hit in text_hits[:8]:
            level = hit.get("level", "chunk")
            icon = LEVEL_ICON.get(level, "•")
            path = hit.get("path", "")
            p_from = hit.get("page_from", "?")
            p_to = hit.get("page_to", "?")
            score = hit.get("score", 0.0)
            text = (hit.get("text") or "")[:500]

            page_str = f"стр. {p_from}" if p_from == p_to else f"стр. {p_from}–{p_to}"
            st.markdown(
                f"**{icon} {path}** &nbsp;·&nbsp; {page_str} &nbsp;·&nbsp; `{score:.3f}`"
            )
            if text:
                st.caption(text + ("…" if len(hit.get("text", "")) > 500 else ""))
            st.divider()

        # Images
        if image_hits:
            st.markdown("**🖼 Найденные изображения**")
            n_cols = min(len(image_hits), 3)
            cols = st.columns(n_cols)
            for col, hit in zip(cols, image_hits[:3]):
                img_path = Path(hit["image_path"])
                caption = f"{hit.get('path', '')} · стр. {hit.get('page_from', '?')}"
                if img_path.exists():
                    col.image(str(img_path), caption=caption, use_container_width=True)
                else:
                    col.caption(f"⚠ Файл не найден: {img_path.name}")


# ── Render history ────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("hits"):
            render_hits(msg["hits"])


# ── Chat input ────────────────────────────────────────────────────────────────
if question := st.chat_input("Введите вопрос о рунах…"):

    # Show user bubble immediately
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question, "hits": None})

    # Build history: last N exchanges before the current question
    n_turns = max_history * 2  # each exchange = 2 messages
    history_slice = st.session_state.messages[-(n_turns + 1) : -1]  # exclude current
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in history_slice
        if m["role"] in ("user", "assistant")
    ]

    # Query and render assistant response
    with st.chat_message("assistant"):
        with st.spinner("Поиск и генерация ответа…"):
            try:
                resp = requests.post(
                    f"{server}/query",
                    json={
                        "question": question,
                        "top_k": top_k,
                        "branch_factor": branch_factor,
                        "history": history,
                    },
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()

                if "detail" in data:
                    answer = f"❌ Ошибка сервера: {data['detail']}"
                    hits: list = []
                else:
                    answer = data.get("answer", "")
                    hits = data.get("context_hits", [])

                st.markdown(answer)
                render_hits(hits)

            except requests.exceptions.ConnectionError:
                answer = "❌ Не удалось подключиться к серверу. Убедитесь, что `python server.py` запущен."
                hits = []
                st.error(answer)
            except Exception as exc:
                answer = f"❌ Ошибка: {exc}"
                hits = []
                st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits})
