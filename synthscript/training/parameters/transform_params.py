from dataclasses import dataclass, field
from typing import Any

from synthscript.transforms.image_transform_pack import ImageTransformPack
from synthscript.transforms.ocr_transform_pack import OCRTransformPack
from synthscript.transforms.transforms import ImageTransform, OCRTransform


@dataclass
class TransformInfo:
    name: str
    arguments: dict[str, Any]
    probability: float


@dataclass
class TransformParams:
    line: list[TransformInfo] = field(default_factory=list)
    paragraph: list[TransformInfo] = field(default_factory=list)
    page: list[TransformInfo] = field(default_factory=list)
    stroke: list[TransformInfo] = field(default_factory=list)
    background: list[TransformInfo] = field(default_factory=list)
    global_image: list[TransformInfo] = field(default_factory=list)

    @staticmethod
    def _transform_info(transform: OCRTransform | ImageTransform) -> TransformInfo:
        return TransformInfo(**transform.get_config())

    @classmethod
    def from_transform_packs(
        cls,
        ocr_transform_pack: OCRTransformPack | None = None,
        image_transform_pack: ImageTransformPack | None = None,
    ) -> "TransformParams":
        params = cls()

        for pack in (ocr_transform_pack, image_transform_pack):
            if pack is not None:
                for stage, transforms in pack.stages.items():
                    setattr(params, stage, [cls._transform_info(t) for t in transforms])
        return params
