from typing import TYPE_CHECKING

from .image_separation_interface import ImageSeparationInterface

if TYPE_CHECKING:
    from .label_studio.label_studio_interface import LabelStudioInterface
    from .online_bucket_interface import OnlineBucketInterface

__all__ = [
    "ImageSeparationInterface",
    "LabelStudioInterface",
    "OnlineBucketInterface",
]


def __getattr__(name: str):
    if name == "LabelStudioInterface":
        from .label_studio.label_studio_interface import LabelStudioInterface

        return LabelStudioInterface
    if name == "OnlineBucketInterface":
        from .online_bucket_interface import OnlineBucketInterface

        return OnlineBucketInterface
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
