import os
from dotenv import load_dotenv

load_dotenv()

HINDSIGHT_API_URL = os.environ.get("HINDSIGHT_API_URL", "https://api.hindsight.vectorize.io")
HINDSIGHT_API_KEY = os.environ["HINDSIGHT_API_KEY"]
HINDSIGHT_BANK_ID = os.environ["HINDSIGHT_BANK_NAME"]

GROQ_API_KEY = os.environ["GROQ_API_KEY"]

GROQ_CHEAP_MODEL = "llama-3.1-8b-instant"
GROQ_STRONG_MODEL = "llama-3.3-70b-versatile"
