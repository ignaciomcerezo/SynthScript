from typing import TYPE_CHECKING

from . import external_interfaces
from .external_interfaces import ImageSeparationInterface
from .page_loader import load_pages
from .page_xml import load_page_xml, save_page_xml, validate_page_xml

if TYPE_CHECKING:
    from .external_interfaces import (
        LabelStudioInterface,
        OnlineBucketInterface,
    )

__all__ = [
    "ImageSeparationInterface",
    "LabelStudioInterface",
    "OnlineBucketInterface",
    "load_page_xml",
    "load_pages",
    "save_page_xml",
    "validate_page_xml",
]


def __getattr__(name: str):
    if name in ("LabelStudioInterface", "OnlineBucketInterface"):
        return getattr(external_interfaces, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
