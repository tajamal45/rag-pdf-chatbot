# 📄 RAG PDF Chatbot

Streamlit app to chat with a PDF. Answers use only the document and cite pages.

**Stack:** Streamlit · pypdf · all-MiniLM-L6-v2 · FAISS · Groq `llama-3.1-8b-instant`

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set your key in `.streamlit/secrets.toml` (see `secrets.toml.example`) or paste it in the sidebar.

## Deploy on Streamlit Cloud

1. Push this repo to GitHub.
2. Go to https://share.streamlit.io -> **New app** -> select the repo, branch `main`, file `app.py`.
3. In **Advanced settings -> Secrets** add:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
4. Deploy.

## Notes
- Scanned (image-only) PDFs are not supported; those pages are skipped.
- Chunks: 800 chars, 100 overlap, top-4 retrieval.
