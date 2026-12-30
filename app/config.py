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

    # OCR for scanned PDFs and image uploads. It only runs on pages that have no
    # text layer, and only when Tesseract is installed (see ocr_available()).
    # 200 DPI is the usual floor for reliable Tesseract output on printed text;
    # higher helps small print but makes rendering slower and memory-heavier.
    ocr_enabled: bool = True
    ocr_dpi: int = 200
    ocr_language: str = "eng"
    # Pages read at the same time, across all uploads. Each one needs roughly 100 MB.
    ocr_workers: int = 2

    # The pricing table on the landing page. Kept here so the page, the quota
    # check and the tier upgrade all read the same numbers.
    free_tier_extractions: int = 50
    pro_tier_extractions: int = 1000
    business_tier_extractions: int = 10000
    free_tier_templates: int = 3

    # Server-wide cap on model calls per UTC day, across every api_key. 0 is off.
    # The per-key quota cannot protect the operator's OpenAI bill on a public demo,
    # because anyone can send a new api_key; this can.
    daily_model_call_cap: int = 0

    stripe_secret_key: str = ""
    stripe_webhook_secret: str = ""
    stripe_pro_price_id: str = ""
    stripe_business_price_id: str = ""

    model_config = {"env_prefix": "DOCTOAPI_"}


settings = Settings()
