import math
from collections.abc import Mapping
from typing import Any

import numpy as np


def configuration_representation(value: Any) -> Any:
    if isinstance(value, np.generic):
        return configuration_representation(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, np.ndarray):
        return configuration_representation(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): configuration_representation(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [configuration_representation(item) for item in value]
    get_config = getattr(value, "get_config", None)
    if callable(get_config):
        return configuration_representation(get_config())
    cls = type(value)
    return {
        "type": "callable" if callable(value) else "object",
        "module": getattr(value, "__module__", cls.__module__),
        "name": getattr(value, "__qualname__", cls.__qualname__),
    }
