# DocuChat - PDF Q&A Assistant

🚀 Live Demo: [Click Here to Open Live App](https://docuchat-riswan.streamlit.app/)

Upload any PDF -> Ask questions -> Answers only from PDF.

Built with Streamlit, OpenAI Embeddings, Cosine Similarity, GPT-4o-mini.


## How it works

1. Upload PDF -> Extract text using PyPDF
2. Split text into small chunks
3. Convert chunks to Vector using `text-embedding-3-small`
4. Find Top-3 similar chunks using Cosine Similarity
5. GPT answers only from those chunks

## Why RAG?

Answers only from YOUR PDF, not from general knowledge. So no wrong answers, no hallucination. Works even if you ask in Tanglish / with typos, because it uses semantic search, not keyword search.

## Run locally
pip install -r requirements.txt 

streamlit run app.py