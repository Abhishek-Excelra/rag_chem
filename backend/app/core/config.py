"""
Application configuration.

Loads environment variables from a `.env` file (see `.env.example`).
Keeping config in one place makes it easy to swap models or paths
without touching the rest of the code.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- Ollama ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "llama3.1:8b"
    ollama_embed_model: str = "nomic-embed-text"

    # --- ChromaDB ---
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection: str = "chem_docs"

    # --- Retrieval ---
    top_k: int = 3

    # --- CORS ---
    frontend_origin: str = "http://localhost:5173"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


# A single shared settings instance imported across the app.
settings = Settings()
