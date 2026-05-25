import os
import io
import csv
import json
import re
from datetime import datetime
import streamlit as st
import anthropic

try:
    from PyPDF2 import PdfReader
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

try:
    from docx import Document as DocxDocument
    DOCX_SUPPORT = True
except ImportError:
    DOCX_SUPPORT = False

try:
    from pptx import Presentation
    PPTX_SUPPORT = True
except ImportError:
    PPTX_SUPPORT = False

WIKI_FILE = "wiki_data.json"
MODEL = "claude-sonnet-4-6"

# ── Storage ───────────────────────────────────────────────────────────────────

def load_wiki() -> dict:
    if os.path.exists(WIKI_FILE):
        with open(WIKI_FILE, "r") as f:
            return json.load(f)
    return {"entries": []}


def save_wiki(data: dict) -> None:
    with open(WIKI_FILE, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ── File parsing ──────────────────────────────────────────────────────────────

def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw = uploaded_file.read()

    if name.endswith(".pdf"):
        if not PDF_SUPPORT:
            raise RuntimeError("PyPDF2 not installed — PDF import unavailable.")
        reader = PdfReader(io.BytesIO(raw))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()

    if name.endswith(".docx"):
        if not DOCX_SUPPORT:
            raise RuntimeError("python-docx not installed — .docx import unavailable.")
        doc = DocxDocument(io.BytesIO(raw))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n\n".join(paragraphs).strip()

    if name.endswith(".pptx"):
        if not PPTX_SUPPORT:
            raise RuntimeError("python-pptx not installed — .pptx import unavailable.")
        prs = Presentation(io.BytesIO(raw))
        slides = []
        for i, slide in enumerate(prs.slides, 1):
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        line = para.text.strip()
                        if line:
                            texts.append(line)
            if texts:
                slides.append(f"[Slide {i}]\n" + "\n".join(texts))
        return "\n\n".join(slides).strip()

    if name.endswith(".csv"):
        text = raw.decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        if not rows:
            return text
        headers = list(rows[0].keys())
        lines = [", ".join(headers)]
        for row in rows:
            lines.append(", ".join(str(v) for v in row.values()))
        return "\n".join(lines)

    if name.endswith(".json"):
        data = json.loads(raw.decode("utf-8", errors="replace"))
        return json.dumps(data, indent=2, ensure_ascii=False)

    # .txt, .md, anything else — decode as text
    return raw.decode("utf-8", errors="replace").strip()


def title_from_filename(name: str) -> str:
    stem = os.path.splitext(name)[0]
    return stem.replace("_", " ").replace("-", " ").title()


# ── LLM helpers ───────────────────────────────────────────────────────────────

def get_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        api_key = st.session_state.get("api_key", "")
    return anthropic.Anthropic(api_key=api_key)


def generate_wiki_entry(title: str, raw_content: str) -> dict:
    client = get_client()
    # Truncate very long content to stay within token limits
    content_excerpt = raw_content[:12000]
    prompt = f"""Convert the following content into a well-structured wiki entry.

Title: {title}
Raw Content:
{content_excerpt}

Return ONLY valid JSON (no markdown fences) with this exact structure:
{{
  "title": "string",
  "summary": "2-3 sentence overview",
  "key_points": ["point 1", "point 2"],
  "sections": [
    {{"heading": "section title", "content": "section body"}}
  ],
  "tags": ["tag1", "tag2"]
}}"""

    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.content[0].text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def stream_chat_response(question: str, wiki_data: dict, history: list):
    client = get_client()
    wiki_context = _build_wiki_context(wiki_data)
    system = (
        "You are a knowledgeable assistant with access to a personal wiki database. "
        "Answer questions using the wiki content below. "
        "If the answer is not in the wiki, say so and offer what general knowledge you have.\n\n"
        f"WIKI DATABASE:\n{wiki_context or 'No wiki entries yet.'}"
    )
    messages = [{"role": m["role"], "content": m["content"]} for m in history[-12:]]
    messages.append({"role": "user", "content": question})
    with client.messages.stream(
        model=MODEL, max_tokens=1024, system=system, messages=messages
    ) as stream:
        for text in stream.text_stream:
            yield text


def _build_wiki_context(wiki_data: dict) -> str:
    parts = []
    for entry in wiki_data.get("entries", []):
        block = [f"=== {entry['title']} ==="]
        if entry.get("summary"):
            block.append(f"Summary: {entry['summary']}")
        if entry.get("key_points"):
            block.append("Key Points: " + " | ".join(entry["key_points"]))
        for sec in entry.get("sections", []):
            block.append(f"{sec['heading']}: {sec['content']}")
        parts.append("\n".join(block))
    return "\n\n".join(parts)


def upsert_entry(entry: dict) -> str:
    """Add or update an entry by title. Returns 'created' or 'updated'."""
    existing_idx = next(
        (
            i
            for i, e in enumerate(st.session_state.wiki_data["entries"])
            if e["title"].lower() == entry["title"].lower()
        ),
        None,
    )
    if existing_idx is not None:
        st.session_state.wiki_data["entries"][existing_idx] = entry
        return "updated"
    st.session_state.wiki_data["entries"].append(entry)
    return "created"


# ── Page setup ────────────────────────────────────────────────────────────────

st.set_page_config(page_title="LLM Wiki + Chatbot", page_icon="📚", layout="wide")

if "wiki_data" not in st.session_state:
    st.session_state.wiki_data = load_wiki()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "api_key" not in st.session_state:
    st.session_state.api_key = os.environ.get("ANTHROPIC_API_KEY", "")

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📚 LLM Wiki")
    st.divider()

    if not st.session_state.api_key:
        st.subheader("API Key")
        key_input = st.text_input("Anthropic API Key", type="password", key="api_key_input")
        if key_input:
            st.session_state.api_key = key_input
            os.environ["ANTHROPIC_API_KEY"] = key_input
            st.success("Key saved for this session.")
    else:
        st.success("API key configured")

    st.divider()
    entries = st.session_state.wiki_data["entries"]
    st.metric("Wiki Entries", len(entries))
    if entries:
        st.subheader("Index")
        for e in entries:
            st.write(f"• {e['title']}")
            if e.get("tags"):
                st.caption(" ".join(f"`{t}`" for t in e["tags"]))

# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_add, tab_import, tab_wiki, tab_chat = st.tabs(
    ["✏️ Add Data", "📂 Import Files", "📖 Wiki", "💬 Chat"]
)

# ═══════════════════════════════════════════════════════════════════════
# TAB 1 — Add Data (manual text input)
# ═══════════════════════════════════════════════════════════════════════
with tab_add:
    st.header("Add Data to Wiki")
    st.caption("Type or paste content — Claude will turn it into a structured wiki entry.")

    col_form, col_preview = st.columns([3, 2], gap="large")

    with col_form:
        input_type = st.selectbox(
            "Input format",
            ["Free Text / Article", "Topic + Notes", "Q&A Pairs", "Code / Technical Doc"],
        )
        title = st.text_input(
            "Entry title *",
            placeholder="e.g., Python Decorators, Climate Change, My Project",
        )

        if input_type == "Free Text / Article":
            content = st.text_area(
                "Paste your content",
                height=320,
                placeholder="Paste any text — articles, notes, documentation, research...",
            )
        elif input_type == "Topic + Notes":
            topic_desc = st.text_area("Topic description / notes", height=200,
                placeholder="Describe the topic. Can be rough bullet points or prose.")
            extra_facts = st.text_area("Additional facts (optional)", height=100,
                placeholder="Any extra facts, dates, figures, or context.")
            content = f"{topic_desc}\n\nAdditional facts:\n{extra_facts}"
        elif input_type == "Q&A Pairs":
            qa_text = st.text_area("Q&A pairs", height=280,
                placeholder="Q: What is X?\nA: X is ...\n\nQ: How does Y work?\nA: Y works by...")
            content = qa_text
        else:
            lang = st.text_input("Language / framework", placeholder="e.g., Python, React")
            code_notes = st.text_area("Code snippets or documentation", height=280,
                placeholder="Paste code, function signatures, or technical documentation.")
            content = f"Language/Framework: {lang}\n\n{code_notes}"

        generate_btn = st.button("Generate Wiki Entry", type="primary", use_container_width=True)

    with col_preview:
        st.subheader("Preview")
        if title:
            st.write(f"**Title:** {title}")
        if content:
            preview = content[:400] + ("..." if len(content) > 400 else "")
            st.text_area("Content snippet", value=preview, height=200, disabled=True)
        else:
            st.info("Fill in the form to see a preview.")

    if generate_btn:
        if not st.session_state.api_key:
            st.error("Please enter your Anthropic API key in the sidebar.")
        elif not title:
            st.warning("Please provide an entry title.")
        elif not content or not content.strip():
            st.warning("Please provide some content.")
        else:
            with st.spinner("Claude is generating your wiki entry..."):
                try:
                    entry = generate_wiki_entry(title, content)
                    entry["created_at"] = datetime.now().isoformat()
                    entry["raw_content"] = content
                    action = upsert_entry(entry)
                    save_wiki(st.session_state.wiki_data)
                    st.success(f"{'Updated' if action == 'updated' else 'Created'}: **{entry['title']}**")
                    st.balloons()
                except json.JSONDecodeError as e:
                    st.error(f"Could not parse Claude's response: {e}")
                except anthropic.AuthenticationError:
                    st.error("Invalid API key.")
                except Exception as e:
                    st.error(f"Error: {e}")

# ═══════════════════════════════════════════════════════════════════════
# TAB 2 — Import Files
# ═══════════════════════════════════════════════════════════════════════
with tab_import:
    st.header("Import Files into Wiki")
    st.markdown(
        "Upload one or more files. Claude will read each file and generate a wiki entry for it.\n\n"
        "**Supported formats:** `.txt` `.md` `.pdf` `.docx` `.pptx` `.csv` `.json`"
    )

    uploaded_files = st.file_uploader(
        "Choose file(s)",
        type=["txt", "md", "pdf", "docx", "pptx", "csv", "json"],
        accept_multiple_files=True,
        help="You can select multiple files at once for batch import.",
    )

    if uploaded_files:
        st.divider()
        st.subheader(f"{len(uploaded_files)} file(s) ready to import")

        # Per-file title override
        file_titles = {}
        with st.expander("Customize entry titles (optional)", expanded=False):
            for uf in uploaded_files:
                default = title_from_filename(uf.name)
                file_titles[uf.name] = st.text_input(
                    f"Title for `{uf.name}`",
                    value=default,
                    key=f"title_{uf.name}",
                )

        col_import, col_info = st.columns([1, 2])
        with col_import:
            import_btn = st.button(
                f"Import {len(uploaded_files)} file(s)", type="primary", use_container_width=True
            )
        with col_info:
            st.caption(
                "Each file will be sent to Claude separately. "
                "Large files are truncated to 12 000 characters."
            )

        if import_btn:
            if not st.session_state.api_key:
                st.error("Please enter your Anthropic API key in the sidebar.")
            else:
                results = []
                progress = st.progress(0, text="Starting import...")

                for idx, uf in enumerate(uploaded_files):
                    title = file_titles.get(uf.name) or title_from_filename(uf.name)
                    progress.progress(
                        (idx) / len(uploaded_files),
                        text=f"Processing `{uf.name}` ({idx + 1}/{len(uploaded_files)})...",
                    )
                    try:
                        text = extract_text(uf)
                        if not text.strip():
                            results.append((uf.name, "skip", "File is empty."))
                            continue
                        entry = generate_wiki_entry(title, text)
                        entry["created_at"] = datetime.now().isoformat()
                        entry["raw_content"] = text
                        entry["source_file"] = uf.name
                        action = upsert_entry(entry)
                        save_wiki(st.session_state.wiki_data)
                        results.append((uf.name, action, entry["title"]))
                    except Exception as e:
                        results.append((uf.name, "error", str(e)))

                progress.progress(1.0, text="Done!")

                # Summary table
                st.subheader("Import results")
                for filename, status, detail in results:
                    if status == "created":
                        st.success(f"**{filename}** → created entry **{detail}**")
                    elif status == "updated":
                        st.info(f"**{filename}** → updated entry **{detail}**")
                    elif status == "skip":
                        st.warning(f"**{filename}** → skipped: {detail}")
                    else:
                        st.error(f"**{filename}** → error: {detail}")

                ok = sum(1 for _, s, _ in results if s in ("created", "updated"))
                st.caption(f"{ok}/{len(uploaded_files)} files imported successfully.")

    else:
        st.info("No files selected yet. Use the uploader above.")

    st.divider()
    st.subheader("File format guide")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**`.txt` / `.md`**
Plain text or Markdown — imported as-is.

**`.pdf`**
Text is extracted page by page (scanned images won't work).

**`.csv`**
Column headers + rows are converted to readable text before being sent to Claude.
""")
    with col2:
        st.markdown("""
**`.docx`**
All paragraphs and table cells are extracted in reading order.

**`.pptx`**
Text is extracted slide-by-slide, labelled `[Slide N]` for context.

**`.json`**
Pretty-printed and sent as text. Works well for config files, API responses, data exports.

**Batch tips**
- Select multiple files with Ctrl/Cmd+click in the file picker.
- Titles default to the filename — customise them in the expander above.
- Re-importing a file with the same title updates the existing entry.
""")

# ═══════════════════════════════════════════════════════════════════════
# TAB 3 — Wiki
# ═══════════════════════════════════════════════════════════════════════
with tab_wiki:
    st.header("Wiki Entries")

    entries = st.session_state.wiki_data["entries"]

    if not entries:
        st.info("No wiki entries yet. Head to **Add Data** or **Import Files** to get started!")
    else:
        search = st.text_input("Search", placeholder="Filter by title, summary, tag, or source file...")

        filtered = entries
        if search:
            q = search.lower()
            filtered = [
                e for e in entries
                if q in e["title"].lower()
                or q in e.get("summary", "").lower()
                or any(q in kp.lower() for kp in e.get("key_points", []))
                or any(q in t.lower() for t in e.get("tags", []))
                or q in e.get("source_file", "").lower()
            ]

        st.caption(f"Showing {len(filtered)} of {len(entries)} entries")

        for entry in filtered:
            with st.expander(f"📄 {entry['title']}", expanded=False):
                meta_parts = []
                if entry.get("tags"):
                    meta_parts.append(" ".join(f"`{t}`" for t in entry["tags"]))
                if entry.get("source_file"):
                    meta_parts.append(f"📎 `{entry['source_file']}`")
                if meta_parts:
                    st.markdown("  ".join(meta_parts))

                st.markdown(f"**Summary**\n\n{entry.get('summary', '—')}")

                if entry.get("key_points"):
                    st.markdown("**Key Points**")
                    for kp in entry["key_points"]:
                        st.markdown(f"- {kp}")

                if entry.get("sections"):
                    st.markdown("---")
                    for sec in entry["sections"]:
                        st.markdown(f"**{sec['heading']}**")
                        st.write(sec["content"])

                created = entry.get("created_at", "")
                if created:
                    st.caption(f"Added {created[:10]}")

                col_edit, col_del, _ = st.columns([1, 1, 5])
                with col_edit:
                    if st.button("Edit", key=f"edit_{entry['title']}"):
                        st.session_state[f"editing_{entry['title']}"] = True

                if st.session_state.get(f"editing_{entry['title']}"):
                    new_content = st.text_area(
                        "Edit raw content",
                        value=entry.get("raw_content", ""),
                        height=200,
                        key=f"raw_{entry['title']}",
                    )
                    save_col, cancel_col, _ = st.columns([1, 1, 5])
                    with save_col:
                        if st.button("Re-generate", key=f"regen_{entry['title']}"):
                            with st.spinner("Re-generating..."):
                                try:
                                    updated = generate_wiki_entry(entry["title"], new_content)
                                    updated["created_at"] = entry.get("created_at", datetime.now().isoformat())
                                    updated["raw_content"] = new_content
                                    idx = st.session_state.wiki_data["entries"].index(entry)
                                    st.session_state.wiki_data["entries"][idx] = updated
                                    save_wiki(st.session_state.wiki_data)
                                    st.session_state[f"editing_{entry['title']}"] = False
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Error: {e}")
                    with cancel_col:
                        if st.button("Cancel", key=f"cancel_{entry['title']}"):
                            st.session_state[f"editing_{entry['title']}"] = False
                            st.rerun()

                with col_del:
                    if st.button("Delete", key=f"del_{entry['title']}"):
                        st.session_state.wiki_data["entries"].remove(entry)
                        save_wiki(st.session_state.wiki_data)
                        st.rerun()

# ═══════════════════════════════════════════════════════════════════════
# TAB 4 — Chat
# ═══════════════════════════════════════════════════════════════════════
with tab_chat:
    st.header("Chat with your Wiki")

    if not st.session_state.wiki_data["entries"]:
        st.warning("Your wiki is empty — add entries first so the chatbot has context.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask anything about your wiki..."):
        if not st.session_state.api_key:
            st.error("Please enter your Anthropic API key in the sidebar.")
        else:
            with st.chat_message("user"):
                st.markdown(prompt)
            st.session_state.chat_history.append({"role": "user", "content": prompt})

            with st.chat_message("assistant"):
                placeholder = st.empty()
                full_response = ""
                try:
                    for chunk in stream_chat_response(
                        prompt, st.session_state.wiki_data, st.session_state.chat_history[:-1]
                    ):
                        full_response += chunk
                        placeholder.markdown(full_response + "▌")
                    placeholder.markdown(full_response)
                except anthropic.AuthenticationError:
                    full_response = "Invalid API key. Please check the sidebar."
                    placeholder.error(full_response)
                except Exception as e:
                    full_response = f"Error: {e}"
                    placeholder.error(full_response)

            st.session_state.chat_history.append({"role": "assistant", "content": full_response})

    if st.session_state.chat_history:
        if st.button("Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()
