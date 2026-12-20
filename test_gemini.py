
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

# Load the same API key used by Wanda
load_dotenv(Path("wanda_agent") / ".env")

api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError(
        "API key not found. Check your wanda_agent/.env file."
    )

client = genai.Client(api_key=api_key)

models = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]

for model_name in models:
    print(f"\nTesting: {model_name}")

    try:
        response = client.models.generate_content(
            model=model_name,
            contents="Reply with exactly: Wanda is working."
        )

        print("SUCCESS")
        print(response.text)

    except Exception as e:
        print("FAILED")
        print(type(e).__name__)
        print(str(e))
