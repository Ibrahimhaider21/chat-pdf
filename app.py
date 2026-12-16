import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page setup
st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")
st.title("Chat with your PDF")
st.caption("Retrieval-Augmented Generation with Streamlit + Groq")

# Substrings used to filter out non-chat models (audio, speech, guard/moderation)
NON_CHAT_KEYWORDS = ("whisper", "orpheus", "safeguard", "guard")


def get_api_key() -> str | None:
    """Read GROQ_API_KEY from Streamlit secrets without hardcoding it."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
        return key.strip() if isinstance(key, str) and key.strip() else None
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_groq_chat_models(api_key: str) -> list[str]:
    """Fetch available models from Groq and keep chat-capable text models."""
    client = Groq(api_key=api_key)
    response = client.models.list()
    models = []
    for item in response.data:
        model_id = getattr(item, "id", "")
        if model_id and not any(k in model_id.lower() for k in NON_CHAT_KEYWORDS):
            models.append(model_id)
    return sorted(models)


def extract_pages_text(uploaded_file) -> list[tuple[int, str]]:
    """Extract non-empty text page by page (1-indexed) from the uploaded PDF."""
    reader = PdfReader(uploaded_file)
    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((page_num, text))
    return pages


def chunk_pages(
    pages: list[tuple[int, str]], chunk_size: int = 1000, overlap: int = 200
) -> list[dict]:
    """Split each page's text into overlapping character chunks while keeping page numbers."""
    chunks: list[dict] = []
    step = max(1, chunk_size - overlap)
    chunk_id = 0

    for page_num, text in pages:
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append({"id": chunk_id, "page": page_num, "text": piece})
                chunk_id += 1
            if start + chunk_size >= len(text):
                break
            start += step

    return chunks


def retrieve_top_chunks(chunks: list[dict], question: str, top_k: int) -> list[dict]:
    """Rank PDF chunks against the question using TF-IDF cosine similarity."""
    if not chunks:
        return []
    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus + [question])

    doc_vectors = tfidf_matrix[:-1]
    query_vector = tfidf_matrix[-1]
    scores = cosine_similarity(query_vector, doc_vectors).flatten()

    ranked_indices = scores.argsort()[::-1][: min(top_k, len(chunks))]
    selected = []
    for idx in ranked_indices:
        item = dict(chunks[idx])
        item["score"] = float(scores[idx])
        selected.append(item)
    return selected


def answer_from_chunks(
    api_key: str, model: str, temperature: float, retrieved: list[dict], question: str
) -> str:
    """Ask Groq to answer strictly from the retrieved PDF chunks with page citations."""
    context_blocks = "\n\n".join(
        f"[Page {item['page']}]\n{item['text']}" for item in retrieved
    )
    system_prompt = (
        "You answer questions using ONLY the provided PDF excerpts.\n"
        "Rules:\n"
        "1. Rely strictly on facts explicitly stated in the PDF excerpts below.\n"
        "2. Mention the exact page number(s) from the excerpts for every claim you make.\n"
        "3. If the answer is not clearly present in the excerpts, reply that the answer is "
        "not in the uploaded PDF. Never guess or use outside knowledge."
    )
    user_prompt = f"PDF EXCERPTS:\n{context_blocks}\n\nQUESTION:\n{question}"

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return completion.choices[0].message.content or "No response returned."


# --- Check API Key ---
api_key = get_api_key()
if not api_key:
    st.error(
        "GROQ_API_KEY is missing! Add `GROQ_API_KEY = \"gsk_...\"` to Streamlit Secrets "
        "(Settings → Secrets on Streamlit Community Cloud, or `.streamlit/secrets.toml` locally)."
    )
    st.stop()

# --- Fetch Chat Models ---
try:
    chat_models = fetch_groq_chat_models(api_key)
except Exception as exc:
    st.error(f"Could not load models from Groq API: {exc}")
    st.stop()

if not chat_models:
    st.warning("No chat models were found for your Groq account.")
    st.stop()

default_model_idx = (
    chat_models.index("llama-3.3-70b-versatile")
    if "llama-3.3-70b-versatile" in chat_models
    else 0
)

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Documents")
    uploaded_pdf = st.file_uploader(
        "Upload a PDF file", type=["pdf"], accept_multiple_files=False
    )

    st.header("Settings")
    selected_model = st.selectbox(
        "Groq model", options=chat_models, index=default_model_idx
    )
    temperature = st.slider(
        "Temperature", min_value=0.0, max_value=1.0, value=0.20, step=0.05
    )
    top_k = st.slider(
        "Chunks retrieved per question", min_value=1, max_value=10, value=5, step=1
    )
    chunk_size = st.slider(
        "Chunk size (characters)", min_value=400, max_value=2000, value=1000, step=100
    )
    chunk_overlap = st.slider(
        "Chunk overlap (characters)", min_value=0, max_value=500, value=200, step=50
    )

    if st.button("Clear chat", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

# --- Main Workspace ---
if uploaded_pdf is None:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

file_signature = f"{uploaded_pdf.name}:{uploaded_pdf.size}"
if st.session_state.get("file_signature") != file_signature:
    st.session_state["file_signature"] = file_signature
    st.session_state["messages"] = []

pages = extract_pages_text(uploaded_pdf)
if not pages:
    st.warning(
        "This PDF does not contain readable text (it may be a scanned image or blank). "
        "Please upload a text-based PDF."
    )
    st.stop()

chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=chunk_overlap)
st.success(f"Loaded **{uploaded_pdf.name}** — {len(pages)} readable page(s), {len(chunks)} chunk(s).")

# Display chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Pages used"):
                for src in msg["sources"]:
                    st.markdown(f"**Page {src['page']}** (similarity: {src['score']:.2f})")
                    st.caption(src["text"])

# Handle new question
question = st.chat_input("Ask a question about your PDF...")
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching PDF and generating answer..."):
            retrieved = retrieve_top_chunks(chunks, question, top_k=top_k)
            try:
                answer = answer_from_chunks(
                    api_key=api_key,
                    model=selected_model,
                    temperature=temperature,
                    retrieved=retrieved,
                    question=question,
                )
            except Exception as exc:
                answer = f"Error calling Groq API: {exc}"

        st.markdown(answer)
        with st.expander("Pages used"):
            for src in retrieved:
                st.markdown(f"**Page {src['page']}** (similarity: {src['score']:.2f})")
                st.caption(src["text"])

        st.session_state["messages"].append(
            {"role": "assistant", "content": answer, "sources": retrieved}
        )
