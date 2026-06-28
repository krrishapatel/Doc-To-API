from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    storage_dir: str = "./data/uploads"
    database_url: str = "sqlite:///./data/doctoapi.db"
    max_file_size_mb: int = 20
    free_tier_extractions: int = 50
    stripe_secret_key: str = ""
    stripe_webhook_secret: str = ""
    stripe_pro_price_id: str = ""
    stripe_business_price_id: str = ""

    model_config = {"env_prefix": "DOCTOAPI_"}


settings = Settings()
