import argparse

import psycopg
from google.genai.errors import APIError

from database import search_chunks
from embeddings import embed_query


parser = argparse.ArgumentParser(description="Search indexed documents.")
parser.add_argument("--query", required=True, help="Search question.")
parser.add_argument("--limit", type=int, default=3, help="Maximum results.")

args = parser.parse_args()

query = args.query.strip()

if not query:
    parser.error("--query must not be empty.")

if args.limit < 1:
    parser.error("--limit must be at least 1.")

try:
    query_vector = embed_query(query)
    results = search_chunks(query_vector, args.limit)
except APIError as error:
    print(f"Gemini request failed. API status: {error.code}")
    raise SystemExit(1)
except ValueError as error:
    print(f"Search failed: {error}")
    raise SystemExit(1)
except psycopg.Error:
    print("Database search failed. Check Docker and database settings.")
    raise SystemExit(1)

if not results:
    print("No stored chunks found.")
else:
    for number, result in enumerate(results, start=1):
        chunk_id, chunk_text, filename, strategy, similarity = result

        print(f"\n--- Result {number} | Similarity: {similarity:.4f} ---")
        print(f"ID: {chunk_id} | File: {filename} | Strategy: {strategy}")
        print(chunk_text)