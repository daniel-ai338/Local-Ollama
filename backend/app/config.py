from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Ollama
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_chat_model: str = "llama3.2"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_timeout: float = 300.0
    embed_batch_size: int = 32

    # Database
    database_url: str = "postgresql://postgres:postgres@127.0.0.1:5432/rag_kb"
    embedding_dimensions: int = 768
    pgvector_ivfflat_lists: int = 100

    # RAG
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieve_top_k: int = 5

    # Voice (Whisper via faster-whisper)
    whisper_model: str = "base"  # tiny | base | small | medium | large


settings = Settings()
