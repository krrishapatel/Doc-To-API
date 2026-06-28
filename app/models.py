from pydantic import BaseModel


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
    confidence: float
    source_pages: list[int]
    template_name: str


class Template(BaseModel):
    id: str
    name: str
    description: str
    schema: DocumentSchema
    created_at: str


class InferSchemaResponse(BaseModel):
    suggested_schema: DocumentSchema
    sample_extraction: dict
    document_type: str
