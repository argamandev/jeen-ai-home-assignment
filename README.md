# Document indexing and semantic search

A Python CLI for indexing PDF and DOCX documents and searching their text by meaning. Gemini generates 768-dimensional embeddings using gemini-embedding-001. PostgreSQL stores them with pgvector. Document text and search queries are sent to the Gemini API.

## Installation (Windows PowerShell)

Use Python (tested with 3.14), Docker Desktop with Linux containers, and a Gemini API key. From the repository root:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
~~~

Set GEMINI_API_KEY, POSTGRES_PASSWORD, and POSTGRES_URL in the local .env file. The database password in the URL must match POSTGRES_PASSWORD. URL-encode any special characters in the URL password. The included .env.example shows the connection-string format.

~~~powershell
docker compose up -d
docker compose exec db pg_isready -U jeen -d jeen_documents
~~~

Once PostgreSQL reports that it is accepting connections, initialize pgvector and the document table:

~~~powershell
docker compose exec db psql -U jeen -d jeen_documents -c "CREATE EXTENSION IF NOT EXISTS vector;"
.\.venv\Scripts\python.exe database.py
~~~

## Index a document

~~~powershell
.\.venv\Scripts\python.exe index_documents.py --file example.docx --strategy sentence
~~~

Use fixed for 500-character chunks with 100 characters of overlap, sentence for punctuation-based splitting, or paragraph for blank-line splitting. example.docx is included. To index a PDF, replace the filename with the path to your PDF. Indexing replaces earlier rows for the same filename and strategy in one transaction. Each row stores id, chunk_text, embedding, filename, split_strategy, and created_at.

## Search and sample output

~~~powershell
.\.venv\Scripts\python.exe search.py --query "When are invoices sent?" --limit 1
~~~

Recorded result from PostgreSQL after indexing example.docx with sentence splitting:

~~~text
--- Result 1 | Similarity: 0.7973 ---
ID: 22 | File: example.docx | Strategy: sentence
Invoices are sent at the beginning of each month.
~~~

The query uses RETRIEVAL_QUERY embeddings and ranks chunks by cosine distance. IDs and scores may differ between runs. A separate recorded PDF run using paragraph splitting printed 'Saved 11 chunks to PostgreSQL.' A database check found 11 rows, all with 768-dimensional embeddings.

## Error handling and limitations

The CLI handles missing or unsupported files, documents without extractable text, embedding and database failures, and empty search results. PDF extraction uses embedded text; scanned PDFs require OCR first. DOCX extraction reads body paragraphs. The database uses filenames to identify documents, so use distinct names when indexing different files with the same strategy.

## Part 2 – Agent Orchestration

The second part of the assignment uses Langflow to coordinate three agents that handle customer support requests. [Download the flow export (JSON)](part-2-langflow/Jeen%20Customer%20Service%20Agent.json) to import it into Langflow.
