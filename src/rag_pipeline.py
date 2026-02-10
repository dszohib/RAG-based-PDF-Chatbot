from transformers import pipeline


def build_llm_pipeline():
    llm = pipeline(
        "text-generation",
        model="distilgpt2",
        max_new_tokens=200
    )
    return llm


def answer_query(query, vectorstore, top_k=3):
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.get_relevant_documents(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful AI assistant.
Answer the question using the context below.

Context:
{context}

Question:
{query}

Answer:
"""

    llm = build_llm_pipeline()
    response = llm(prompt)[0]["generated_text"]

    return response, docs
