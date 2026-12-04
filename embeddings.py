import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from httpx import RequestError

def embed_document(text, task_type="RETRIEVAL_DOCUMENT"):
    load_dotenv(Path(__file__).parent / ".env")
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or not api_key.strip():
        raise ValueError("Missing GEMINI_API_KEY.")

    try:
        with genai.Client(api_key=api_key) as client:
            response = client.models.embed_content(
                model="gemini-embedding-001",
                contents=text,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=768,
                ),
            )
    except RequestError:
        raise ValueError(
            "Could not reach Gemini. Check your internet connection and try again."
        ) from None

    if not response.embeddings:
        raise ValueError("Gemini returned no embedding.")

    vector = response.embeddings[0].values

    if vector is None or len(vector) != 768:
        raise ValueError("Gemini returned an invalid embedding.")

    return vector

def embed_query(text):
    return embed_document(text, task_type="RETRIEVAL_QUERY")