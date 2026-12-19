from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr

base_config = SettingsConfigDict(
    env_file="./.env", extra="ignore", env_ignore_empty=True
)


class DatabaseSettings(BaseSettings):
    POSTGRES_DB: str
    POSTGRES_USER: str
    POSTGRES_PASSWORD: SecretStr
    POSTGRES_HOST: str
    POSTGRES_PORT: int

    @property
    def POSTGRES_URL(self):
        return f"postgresql+psycopg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD.get_secret_value()}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    model_config = base_config

class ChunkingSettings(BaseSettings):
    PARENT_MAX_TOKENS: int
    SMALL_SECTION_MERGE_THRESHOLD: int
    CHILD_MAX_TOKENS: int
    CHILD_OVERLAP_TOKENS: int
    TABLE_ROW_HARD_MAX_TOKENS: int
    ENCODING_NAME: str

    model_config = base_config

class EmbeddingModelSettings(BaseSettings):
    BASE_URL: str
    EMBEDDING_MODEL: str
    EMBEDDING_DIMENSIONS: int
    EMBEDDING_NUM_CTX: int
    EMBEDDING_BATCH_SIZE: int
    EMBEDDING_KEEP_ALIVE_S: int
    EMBEDDING_TIMEOUT_S: float

    model_config = base_config

database_settings = DatabaseSettings()
chunking_settings = ChunkingSettings()
embedding_settings = EmbeddingModelSettings()