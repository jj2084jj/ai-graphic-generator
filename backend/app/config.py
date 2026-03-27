from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    app_name: str = "AI Graphic Generator"
    debug: bool = True

    # Database
    database_url: str = "sqlite+aiosqlite:///./data/app.db"

    # Replicate
    replicate_api_token: str = ""
    replicate_sdxl_model: str = "stability-ai/sdxl:7762fd07cf82c948538e41f63f77d685e02b063e37e496e96eefd46c929f9bdc"

    # OpenAI (fallback)
    openai_api_key: str = ""

    # Storage
    upload_dir: str = "./uploads"
    max_upload_size_mb: int = 10

    # Generation defaults
    default_width: int = 1024
    default_height: int = 1024
    default_num_inference_steps: int = 30
    default_guidance_scale: float = 7.5

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()
