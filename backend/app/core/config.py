"""
Application configuration.

Loads environment variables from a `.env` file (see `.env.example`).
Why centralize?  So you can swap the LLM, the embedding model, the
Chroma path or the frontend origin without editing source code.

How `pydantic-settings` works:
  Each class attribute below maps to an env var with the same name
  (case-insensitive). Defaults are used if the env var is missing.
  Example: setting `OLLAMA_LLM_MODEL=deepseek-r1:8b` in `.env` will
  override `ollama_llm_model` here.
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
