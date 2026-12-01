import numpy as np
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import os
from pypdf import PdfReader

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

st.title("📄 DocuChat - PDF Q&A Assistant")
st.write("Upload any PDF (Resume, Company Policy, College Notes) -> Ask questions -> Answers only from PDF.")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    # 1. Read PDF
    reader = PdfReader(uploaded_file)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"

    # 2. Chunking - 1000 chars per chunk
    chunks = [full_text[i:i+1000] for i in range(0, len(full_text), 1000)]
    st.success(f"PDF loaded! {len(chunks)} chunks ready.")

    question = st.text_input("Ask your question:")

    if st.button("Ask"):
        if question:
            # 3. Question -> Vector
            q_vector = np.array(client.embeddings.create(
                model="text-embedding-3-small",
                input=question
            ).data[0].embedding)

            # 4. Embed chunks and score
            scored = []
            for chunk in chunks:
                c_vector = np.array(client.embeddings.create(
                    model="text-embedding-3-small",
                    input=chunk
                ).data[0].embedding)
                score = similarity(q_vector, c_vector)
                scored.append((score, chunk))

            # 5. Top-3
            top_chunks = sorted(scored, key=lambda x: x[0], reverse=True)[:3]
            context = "\n\n".join([c for _, c in top_chunks])

            # 6. Answer only from PDF
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Answer ONLY from the given context. If not in context, say 'Not found in PDF.'"},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
                ]
            )
            st.write(response.choices[0].message.content)