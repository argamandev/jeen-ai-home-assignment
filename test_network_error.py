from unittest.mock import patch

from httpx import ConnectError

from embeddings import embed_document


with patch(
    "embeddings.genai.Client",
    side_effect=ConnectError("Simulated connection failure"),
):
    try:
        embed_document("Test text.")
    except ValueError as error:
        expected = (
            "Could not reach Gemini. "
            "Check your internet connection and try again."
        )

        if str(error) != expected:
            raise AssertionError(f"Unexpected error: {error}")

        print(f"PASS: {error}")
    else:
        raise AssertionError("Expected a connection error to be handled.")