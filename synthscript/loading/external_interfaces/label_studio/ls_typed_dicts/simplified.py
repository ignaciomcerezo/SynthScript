from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .aggregates import _AnnotationFields, _TaskFields
from .results import BaseResult, PolygonResult, RectangleResult, RelationResult


class SimplifiedTextCorrectionValue(BaseModel):
    text: list[str]


class SimplifiedTextCorrectionResult(BaseResult):
    type: Literal["textarea"]
    value: SimplifiedTextCorrectionValue


SimplifiedResultItem = Annotated[
    SimplifiedTextCorrectionResult | RectangleResult | PolygonResult | RelationResult,
    Field(discriminator="type"),
]


class SimplifiedAnnotation(_AnnotationFields):
    result: list[SimplifiedResultItem]


class SimplifiedTask(_TaskFields):
    annotations: list[SimplifiedAnnotation]
