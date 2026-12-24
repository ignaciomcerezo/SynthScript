from pydantic import BaseModel


class TextRegionValue(BaseModel):
    start: int | None = None
    end: int | None = None
    text: str | list[str] | None = None
    labels: list[str] | None = None


class TextCorrectionValue(BaseModel):
    start: int | None = None
    end: int | None = None
    text: str | list[str] | None = None


class RectangleValue(BaseModel):
    x: float | int
    y: float | int
    width: float | int
    height: float | int
    rotation: float | int
    rectanglelabels: list[str] | None = None


class PolygonValue(BaseModel):
    points: list[list[float | int]]
    closed: bool | None = None
    polygonlabels: list[str] | None = None
