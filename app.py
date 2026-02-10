import os
import streamlit as st

from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import split_text
from src.embeddings_store import create_vectorstore, load_vectorstore
from src.rag_pipeline import answer_query

st.set_page_config(page_title="📄 RAG PDF Chatbot", layout="wide")

st.title("📄 RAG-based PDF Chatbot (LLM + FAISS)")
st.write("Upload your PDF, then ask questions. The bot will answer using document context.")

os.makedirs("data/uploaded_pdfs", exist_ok=True)

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    pdf_path = os.path.join("data/uploaded_pdfs", uploaded_file.name)

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success(f"✅ Uploaded: {uploaded_file.name}")

    with st.spinner("Extracting text from PDF..."):
        pdf_text = extract_text_from_pdf(pdf_path)

    st.subheader("📌 Extracted Text Preview")
    st.text_area("PDF Text", pdf_text[:2000], height=200)

    with st.spinner("Splitting text into chunks..."):
        chunks = split_text(pdf_text)

    st.write(f"✅ Total Chunks Created: {len(chunks)}")

    with st.spinner("Creating FAISS vector database..."):
        vectorstore = create_vectorstore(chunks)

    st.success("✅ Vector store created successfully!")

    st.subheader("💬 Ask Questions from PDF")

    query = st.text_input("Enter your question:")

    if query:
        with st.spinner("Generating answer..."):
            response, docs = answer_query(query, vectorstore)

        st.subheader("🤖 Answer")
        st.write(response)

        st.subheader("📌 Source Chunks Used")
        for i, doc in enumerate(docs):
            st.write(f"### Chunk {i+1}")
            st.write(doc.page_content[:800])
            st.write("---")

else:
    st.info("📌 Please upload a PDF to begin.")
