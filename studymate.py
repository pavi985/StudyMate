import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# --- STREAMLIT PAGE CONFIG ---
st.set_page_config(page_title="PDF Chat with RAG", layout="wide")

# --- TITLE ---
st.title("📄 Chat with Your PDFs using RAG")

# --- 1. Upload PDFs ---
pdf_docs = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

# --- 2. Extract Text ---
def extract_text_with_pymupdf(docs):
    all_text = ""
    for pdf in docs:
        doc = fitz.open(stream=pdf.read(), filetype="pdf")
        for page in doc:
            all_text += page.get_text()
    return all_text

# --- 3. Chunking ---
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# --- 4. Embeddings ---
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@st.cache_resource
def embed_chunks(chunks, model):
    embeddings = model.encode(chunks, convert_to_numpy=True)
    return embeddings

def embed_query(query, model):
    return model.encode([query], convert_to_numpy=True)[0]

# --- 5. FAISS Index ---
def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

def search_index(index, query_embedding, k=5):
    distances, indices = index.search(np.array([query_embedding]), k)
    return indices[0]

# --- 6. Mock Answer Generator ---
def generate_answer_with_mixtral(chunks, query):
    context = "\n\n".join(chunks)
    return f"🧠 **Mocked Answer:**\n\n> Based on the context:\n\n{context[:500]}...\n\n**Query:** {query}"

# --- MAIN APP LOGIC ---
if pdf_docs:
    with st.spinner("Processing your documents..."):
        raw_text = extract_text_with_pymupdf(pdf_docs)
        chunks = chunk_text(raw_text)

        model = load_embedding_model()
        embeddings = embed_chunks(chunks, model)
        index = build_faiss_index(embeddings)

    # --- Chat Interface ---
    query = st.chat_input("Ask something about your PDFs...")
    if query:
        with st.chat_message("user"):
            st.markdown(query)

        with st.spinner("Thinking..."):
            query_embedding = embed_query(query, model)
            top_indices = search_index(index, query_embedding, k=5)
            relevant_chunks = [chunks[i] for i in top_indices]

            answer = generate_answer_with_mixtral(relevant_chunks, query)

        with st.chat_message("assistant"):
            st.markdown(answer)
