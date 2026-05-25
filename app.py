import os
import json
import re
from datetime import datetime
import streamlit as st
import anthropic

WIKI_FILE = "wiki_data.json"
MODEL = "claude-sonnet-4-6"

# ── Storage ──────────────────────────────────────────────────────────────────

def load_wiki() -> dict:
    if os.path.exists(WIKI_FILE):
        with open(WIKI_FILE, "r") as f:
            return json.load(f)
    return {"entries": []}


def save_wiki(data: dict) -> None:
    with open(WIKI_FILE, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ── LLM helpers ──────────────────────────────────────────────────────────────

def get_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        api_key = st.session_state.get("api_key", "")
    return anthropic.Anthropic(api_key=api_key)


def generate_wiki_entry(title: str, raw_content: str) -> dict | None:
    client = get_client()
    prompt = f"""Convert the following content into a well-structured wiki entry.

Title: {title}
Raw Content:
{raw_content}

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
    # Strip optional markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def stream_chat_response(question: str, wiki_data: dict, history: list):
    """Yield text chunks from Claude using the wiki as context."""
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
        model=MODEL,
        max_tokens=1024,
        system=system,
        messages=messages,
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


# ── Page setup ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LLM Wiki + Chatbot",
    page_icon="📚",
    layout="wide",
)

# ── Session state init ────────────────────────────────────────────────────────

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
        key_input = st.text_input(
            "Anthropic API Key", type="password", key="api_key_input"
        )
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

tab_add, tab_wiki, tab_chat = st.tabs(["➕ Add Data", "📖 Wiki", "💬 Chat"])

# ═══════════════════════════════════════════════════════════════════════
# TAB 1 — Add Data
# ═══════════════════════════════════════════════════════════════════════
with tab_add:
    st.header("Add Data to Wiki")
    st.markdown(
        "Enter any content below and Claude will structure it into a wiki entry."
    )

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
            topic_desc = st.text_area(
                "Topic description / notes",
                height=200,
                placeholder="Describe the topic. Can be rough bullet points or prose.",
            )
            extra_facts = st.text_area(
                "Additional facts (optional)",
                height=100,
                placeholder="Any extra facts, dates, figures, or context.",
            )
            content = f"{topic_desc}\n\nAdditional facts:\n{extra_facts}"
        elif input_type == "Q&A Pairs":
            st.markdown("Add one or more Q&A pairs:")
            qa_text = st.text_area(
                "Q&A pairs",
                height=280,
                placeholder="Q: What is X?\nA: X is ...\n\nQ: How does Y work?\nA: Y works by...",
            )
            content = qa_text
        else:  # Code / Technical Doc
            lang = st.text_input("Language / framework", placeholder="e.g., Python, React")
            code_notes = st.text_area(
                "Code snippets or documentation",
                height=280,
                placeholder="Paste code, function signatures, or technical documentation.",
            )
            content = f"Language/Framework: {lang}\n\n{code_notes}"

        generate_btn = st.button(
            "Generate Wiki Entry", type="primary", use_container_width=True
        )

    with col_preview:
        st.subheader("Preview")
        if title:
            st.write(f"**Title:** {title}")
        if "content" in dir() and content:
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

                    # Upsert by title (case-insensitive)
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
                        st.success(f"Updated: **{entry['title']}**")
                    else:
                        st.session_state.wiki_data["entries"].append(entry)
                        st.success(f"Created: **{entry['title']}**")

                    save_wiki(st.session_state.wiki_data)
                    st.balloons()

                except json.JSONDecodeError as e:
                    st.error(f"Could not parse Claude's response as JSON: {e}")
                except anthropic.AuthenticationError:
                    st.error("Invalid API key. Please check your Anthropic API key.")
                except Exception as e:
                    st.error(f"Error: {e}")

# ═══════════════════════════════════════════════════════════════════════
# TAB 2 — Wiki
# ═══════════════════════════════════════════════════════════════════════
with tab_wiki:
    st.header("Wiki Entries")

    entries = st.session_state.wiki_data["entries"]

    if not entries:
        st.info(
            "No wiki entries yet. Head to the **Add Data** tab to create your first entry!"
        )
    else:
        search = st.text_input(
            "Search", placeholder="Filter by title, summary, or tag..."
        )

        filtered = entries
        if search:
            q = search.lower()
            filtered = [
                e
                for e in entries
                if q in e["title"].lower()
                or q in e.get("summary", "").lower()
                or any(q in kp.lower() for kp in e.get("key_points", []))
                or any(q in t.lower() for t in e.get("tags", []))
            ]

        st.caption(f"Showing {len(filtered)} of {len(entries)} entries")

        for entry in filtered:
            with st.expander(f"📄 {entry['title']}", expanded=False):
                # Tags row
                if entry.get("tags"):
                    st.markdown(
                        " ".join(f"`{t}`" for t in entry["tags"]),
                        unsafe_allow_html=False,
                    )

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
                    if st.button("Edit raw", key=f"edit_{entry['title']}"):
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
                                    updated = generate_wiki_entry(
                                        entry["title"], new_content
                                    )
                                    updated["created_at"] = entry.get(
                                        "created_at", datetime.now().isoformat()
                                    )
                                    updated["raw_content"] = new_content
                                    idx = st.session_state.wiki_data[
                                        "entries"
                                    ].index(entry)
                                    st.session_state.wiki_data["entries"][
                                        idx
                                    ] = updated
                                    save_wiki(st.session_state.wiki_data)
                                    st.session_state[
                                        f"editing_{entry['title']}"
                                    ] = False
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
# TAB 3 — Chat
# ═══════════════════════════════════════════════════════════════════════
with tab_chat:
    st.header("Chat with your Wiki")

    if not st.session_state.wiki_data["entries"]:
        st.warning(
            "Your wiki is empty — add some entries first so the chatbot has context to draw from."
        )

    # Render chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask anything about your wiki..."):
        if not st.session_state.api_key:
            st.error("Please enter your Anthropic API key in the sidebar.")
        else:
            with st.chat_message("user"):
                st.markdown(prompt)
            st.session_state.chat_history.append(
                {"role": "user", "content": prompt}
            )

            with st.chat_message("assistant"):
                placeholder = st.empty()
                full_response = ""
                try:
                    for chunk in stream_chat_response(
                        prompt,
                        st.session_state.wiki_data,
                        st.session_state.chat_history[:-1],
                    ):
                        full_response += chunk
                        placeholder.markdown(full_response + "▌")
                    placeholder.markdown(full_response)
                except anthropic.AuthenticationError:
                    full_response = "Invalid API key. Please check your Anthropic API key in the sidebar."
                    placeholder.error(full_response)
                except Exception as e:
                    full_response = f"Error: {e}"
                    placeholder.error(full_response)

            st.session_state.chat_history.append(
                {"role": "assistant", "content": full_response}
            )

    # Clear chat
    if st.session_state.chat_history:
        if st.button("Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()
