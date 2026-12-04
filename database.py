import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

import json

def get_connection():
    load_dotenv(Path(__file__).parent / ".env")
    postgres_url = os.getenv("POSTGRES_URL")

    if not postgres_url or not postgres_url.strip():
        raise ValueError("Missing POSTGRES_URL.")

    return psycopg.connect(postgres_url, connect_timeout=10)


def initialize_database():
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    chunk_text TEXT NOT NULL,
                    embedding vector(768) NOT NULL,
                    filename TEXT NOT NULL,
                    split_strategy TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)

            cursor.execute("SELECT COUNT(*) FROM document_chunks")
            count = cursor.fetchone()[0]

    return count

def save_chunks(chunks, embeddings, filename, split_strategy):
    if not chunks:
        raise ValueError("Cannot save an empty list of chunks.")

    if len(chunks) != len(embeddings):
        raise ValueError("Each chunk must have one embedding.")

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM document_chunks
                WHERE filename = %s AND split_strategy = %s
                """,
                (filename, split_strategy),
            )

            for chunk, vector in zip(chunks, embeddings):
                vector_text = json.dumps(vector, allow_nan=False)

                cursor.execute(
                    """
                    INSERT INTO document_chunks
                        (chunk_text, embedding, filename, split_strategy)
                    VALUES (%s, %s::vector, %s, %s)
                    """,
                    (chunk, vector_text, filename, split_strategy),
                )

    return len(chunks)

def search_chunks(query_vector, limit=3):
    vector_text = json.dumps(query_vector, allow_nan=False)

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, chunk_text, filename, split_strategy,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vector_text, vector_text, limit),
            )

            results = cursor.fetchall()

    return results

if __name__ == "__main__":
    try:
        count = initialize_database()
    except ValueError as error:
        print(error)
        raise SystemExit(1)
    except psycopg.Error:
        print("Database setup failed. Check Docker, connection settings, and pgvector.")
        raise SystemExit(1)

    print(f"Database ready. Stored chunks: {count}")