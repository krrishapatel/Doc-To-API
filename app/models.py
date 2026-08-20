from pydantic import BaseModel, Field


class SchemaField(BaseModel):
    name: str
    type: str  # "string", "number", "boolean", "array", "object"
    description: str
    required: bool = True


class DocumentSchema(BaseModel):
    name: str
    description: str
    fields: list[SchemaField]


class ExtractionResult(BaseModel):
    data: dict
    # Self-reported by the model, not measured. It is the number the LLM chose
    # when asked how confident it was, so treat it as a hint and not as a
    # calibrated probability. Nothing here validates it against the document.
    confidence: float
    # Also self-reported: the pages the model says it used, not a verified span.
    source_pages: list[int]
    template_name: str


class Template(BaseModel):
    id: str
    name: str
    description: str
    # Called document_schema in Python because a field named `schema` shadows an
    # attribute of BaseModel, which pydantic warns about on every import. The
    # alias keeps both the stored JSON and the API response spelled "schema", so
    # existing template files and clients are unaffected.
    document_schema: DocumentSchema = Field(alias="schema")
    created_at: str

    model_config = {"populate_by_name": True}


class InferSchemaResponse(BaseModel):
    suggested_schema: DocumentSchema
    sample_extraction: dict
    document_type: str
