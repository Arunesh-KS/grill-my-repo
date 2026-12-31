from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Always resolve paths relative to the project root (grill-my-repo/),
# regardless of which folder you run a command from.
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    gemini_api_key: str
    gemini_strong_model: str = "gemini-3.8-flash"
    gemini_fast_model: str = "gemini-3.5-flash-lite"

    database_url: str
    qdrant_url: str = "http://localhost:6333"
    temp_repos_dir: Path = Path("./temp_repos")

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Lets us add LiveKit keys later without breaking older scripts
    )

    @property
    def resolved_temp_repos_dir(self) -> Path:
        if self.temp_repos_dir.is_absolute():
            return self.temp_repos_dir
        return (BASE_DIR / self.temp_repos_dir).resolve()


settings = Settings()