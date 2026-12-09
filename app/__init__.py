"""Task & Notes Agent package.

Loads environment variables from .env as soon as the package is imported,
so every module (agent, llm, main, cli) sees the same configuration.
"""
from dotenv import load_dotenv

load_dotenv()
