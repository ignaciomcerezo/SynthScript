from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from PIL import Image


@dataclass
class UnslothFormatter:
    """Formatter, pickable (so ti can be used for dataset workers)."""

    instruction_text: str

    def __call__(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        image = sample["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": self.instruction_text,
                        },
                        {
                            "type": "image",
                            "image": image,
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": sample["text"]}],
                },
            ]
        }


def prepare_unsloth_formatter(instruction_text: str) -> UnslothFormatter:
    """Return the existing message format as a worker-safe callable."""
    return UnslothFormatter(instruction_text)
