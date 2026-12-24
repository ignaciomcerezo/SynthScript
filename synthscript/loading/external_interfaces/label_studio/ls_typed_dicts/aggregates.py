from typing import Annotated, Any

from pydantic import BaseModel, Field

from .results import (
    PolygonResult,
    RectangleResult,
    RelationResult,
    TextCorrectionResult,
    TextRegionResult,
)

ResultItem = Annotated[
    TextRegionResult
    | TextCorrectionResult
    | RectangleResult
    | PolygonResult
    | RelationResult,
    Field(discriminator="type"),
]

ResultItemNotRelation = (
    TextRegionResult | TextCorrectionResult | RectangleResult | PolygonResult
)


class _AnnotationFields(BaseModel):
    id: int
    completed_by: int | None = None
    result_count: int | None = None
    was_cancelled: bool | None = None
    ground_truth: bool | None = None
    created_at: str | None = None
    updated_at: str | None = None
    lead_time: float | None = None
    unique_id: str | None = None
    bulk_created: bool | None = None
    task: int | None = None
    project: int | None = None
    updated_by: int | None = None

    draft_created_at: str | None = None
    import_id: int | None = None
    last_action: Any = None
    last_created_by: Any = None
    parent_annotation: int | None = None
    parent_prediction: Any = None
    prediction: dict | None = Field(default_factory=dict)


class RawAnnotation(_AnnotationFields):
    result: list[ResultItem]


class TaskData(BaseModel):
    image_url: str
    transcription: str | None = None


class _TaskFields(BaseModel):
    id: int
    data: TaskData
    inner_id: int | None = None
    file_upload: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    project: int | None = None
    updated_by: int | None = None
    drafts: list[Any] | None = None
    predictions: list[Any] | None = None
    meta: dict | None = None

    total_annotations: int | None = None
    cancelled_annotations: int | None = None
    total_predictions: int | None = None

    comment_authors: list[Any] | None = None
    comment_count: int | None = None
    unresolved_comment_count: int | None = None
    last_comment_updated_at: Any = None


class LabelStudioTask(_TaskFields):
    annotations: list[RawAnnotation]
