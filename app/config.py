from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    max_file_size_mb: int = 20

    # How many text pages of a document are shown to the model when inferring a
    # schema. Inference only needs enough of the document to recognize its shape,
    # and the whole thing would be paid for on every /infer call. Extraction, by
    # contrast, sends every page, because a field can be anywhere.
    infer_page_limit: int = 5

    # The pricing table on the landing page. Kept here so the page, the quota
    # check and the tier upgrade all read the same numbers.
    free_tier_extractions: int = 50
    pro_tier_extractions: int = 1000
    business_tier_extractions: int = 10000
    free_tier_templates: int = 3

    stripe_secret_key: str = ""
    stripe_webhook_secret: str = ""
    stripe_pro_price_id: str = ""
    stripe_business_price_id: str = ""

    model_config = {"env_prefix": "DOCTOAPI_"}


settings = Settings()
