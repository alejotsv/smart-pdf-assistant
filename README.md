# Smart PDF RAG Assistant

Ask questions about three documents: the U.S. Constitution, the GDPR, and "Attention Is All You Need" (the Transformer paper).

**Live app:** https://smart-pdf-assistant.streamlit.app/

## How it works

1. **Routing:** Claude classifies the question into one of the three documents (or declines if it fits none).
2. **Retrieval:** the question is embedded locally with `all-MiniLM-L6-v2` (sentence-transformers) and the 5 closest text chunks are pulled from that document's FAISS index in `vectordb/`.
3. **Answer:** Claude answers from those chunks only, and says so if the answer isn't there.

Both Claude calls go through `rag_engine/llm.py`.

## Model

Claude Haiku 4.5 on Amazon Bedrock (`us-east-1`), set in `CLAUDE_MODEL_ID` in `rag_engine/llm.py`. It's the cheapest Claude model this AWS account can call. Bedrock usage is billed to the AWS account.

## Hosting and deployment

Hosted on Streamlit Community Cloud (Python 3.13), from this repo's `main` branch, main module `app.py`. Pushing to `main` redeploys the app.

`requirements.txt` installs the CPU-only build of PyTorch (Streamlit Cloud has no GPU; the default build adds about 3 GB of CUDA libraries and made deploys very slow).

### Secrets

Set in the app's **Settings → Secrets** on Streamlit Cloud (TOML):

```toml
AWS_ACCESS_KEY_ID = "..."
AWS_SECRET_ACCESS_KEY = "..."
```

Streamlit exposes top-level secrets as environment variables, which is where boto3 reads them.

## Run locally

```bash
pip install -r requirements.txt
# put AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env (or use your AWS CLI credentials)
streamlit run app.py
```

## Rebuilding the indexes

The FAISS indexes in `vectordb/` are prebuilt from the PDFs in `data/`. To rebuild one:

```bash
pip install -r requirements-dev.txt   # adds PyMuPDF
python generate_index_constitution.py # or _gdpr / _attention
```
