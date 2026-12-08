import os
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://beta.hapuppy.com/v1")
DATABASE_URL = os.getenv("DATABASE_URL")
PORT = int(os.getenv("PORT", "8000"))

# Simple warning if API key is not set
if not OPENAI_API_KEY or OPENAI_API_KEY == "your_openai_api_key_here":
    print("[WARNING] OPENAI_API_KEY is not set or using the placeholder. Please set it in your .env file.")
else:
    masked_key = f"{OPENAI_API_KEY[:10]}...{OPENAI_API_KEY[-4:]}" if len(OPENAI_API_KEY) > 14 else "Invalid Key"
    print(f"[INFO] Loaded OpenAI API Key: {masked_key}")
    print(f"[INFO] Loaded OpenAI Base URL: {OPENAI_API_BASE}")
