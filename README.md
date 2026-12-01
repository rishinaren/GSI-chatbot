# GSI Standards RAG

Citation-first RAG chatbot for geotextiles / standards research.

## Architecture

**Tools**

- **Frontend:** React, hosted on AWS Amplify
- **Backend:** Python (FastAPI) on AWS App Runner
- **Vector DB:** Pinecone (embeddings with `llama-text-embed-v2`)
- **LLM:** OpenAI GPT-6-luna
- **Auth:** AWS Cognito, plus Gmail for one-time login codes
- **Storage:** AWS S3 (standard PDFs), DynamoDB (chats)
- **CI/CD:** GitHub Actions

**Data flow**

User asks a question → question is embedded → relevant chunks pulled from
Pinecone (plus a keyword index for exact matches like GM13) → chunks and
question sent to GPT-6-luna → answer written with citations → server checks
every citation against the chunks → answer and sources shown to the user,
chat saved in DynamoDB

**Where data lives**

| Information | Location |
| --- | --- |
| Standard PDFs and design guides | AWS S3 |
| Searchable chunks of each document | Pinecone, with a backup index file in S3 |
| Video titles and transcripts | Server code, with a copy in S3 |
| User accounts | AWS Cognito |
| Chats, projects, preferences, ratings, admin list | AWS DynamoDB |
| API keys and passwords | AWS Secrets Manager |

**Sign-in and security**

- **GSI members:** email and password
- **Subscribers:** password, then a one-time code emailed from the GSI Gmail account
- **Admins:** a named list of emails; only admins see the admin portal
- Every document link and chat request checks the user's login; all traffic is HTTPS
- API keys and passwords live in AWS Secrets Manager, never in the code

## Local development

```bash
pip install -e ".[api,pdf,pinecone,llm,auth,aws,dev]"
standards-rag ingest documents/ --out data/index/standards-index.json
MEMBERSHIP_DEMO_MODE=1 uvicorn standards_rag.api:app --reload
cd frontend && npm install && npm run dev
```

See [DEPLOYMENT.md](DEPLOYMENT.md) for AWS deployment.

## Design guidance

`Designing with Geosynthetics`, 6th Edition, is indexed separately from
standards. Its vectors use the Pinecone `design-guidance` namespace and its
runtime metadata uses `data/index/design-guidance.json`.

```bash
python scripts/ingest_design_guidance.py /path/to/books.zip \
  --s3-uri s3://your-runtime-assets-bucket/
```

The command replaces only the design-guidance namespace, verifies its vector
count, and uploads the separate index plus both source PDFs for citations.
