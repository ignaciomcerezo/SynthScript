from typing import Literal

from pydantic import BaseModel

from synthscript.loading.external_interfaces.label_studio.ls_typed_dicts.values import (
    PolygonValue,
    RectangleValue,
    TextCorrectionValue,
    TextRegionValue,
)


class BaseResult(BaseModel):
    id: str
    type: str
    from_name: str | None = None
    to_name: str | None = None
    origin: str | None = None


class ImageBaseResult(BaseResult):
    original_width: int | None = None
    original_height: int | None = None
    image_rotation: int | float | None = None


class TextRegionResult(BaseResult):
    type: Literal["labels", "hypertextlabels"]
    value: TextRegionValue


class TextCorrectionResult(BaseResult):
    type: Literal["textarea"]
    value: TextCorrectionValue


class RectangleResult(ImageBaseResult):
    type: Literal["rectanglelabels"]
    value: RectangleValue


class PolygonResult(ImageBaseResult):
    type: Literal["polygonlabels"]
    value: PolygonValue


class RelationResult(BaseModel):
    from_id: str
    to_id: str
    type: Literal["relation"]
    direction: str | None = None
