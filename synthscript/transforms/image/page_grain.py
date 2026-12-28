import numpy as np

from synthscript.shared.parameters import Parameter
from synthscript.transforms.transforms import BackgroundTransform


class PageGrain(BackgroundTransform):
    """Adds fine Gaussian grain to the paper before strokes are composited.

    ``intensity`` is the noise standard deviation as a fraction of the image's
    value range (e.g. 0.02 gives a standard deviation of 5.1 for uint8 images).
    Floating-point images are expected in [0, 1]. Grain is shared across colour
    channels; an alpha channel, when present, is preserved. The input is not
    modified, and the result retains its shape and dtype.
    """

    def __init__(self, intensity: Parameter | float = 0.02, *, probability: float = 1):
        self.intensity = Parameter(intensity)
        self.probability = probability

    def __call__(self, image: np.ndarray) -> np.ndarray:
        intensity = max(0.0, float(self.intensity()))
        if intensity == 0 or image.size == 0:
            return image.copy()

        if np.issubdtype(image.dtype, np.integer):
            limits = np.iinfo(image.dtype)
            low, high = limits.min, limits.max
        elif np.issubdtype(image.dtype, np.floating):
            low, high = 0.0, 1.0
        else:
            raise ValueError("PageGrain requires an integer or floating-point image.")

        grain = self.rng.normal(0.0, intensity * (high - low), image.shape[:2])
        if image.ndim == 2:
            # Keep the same float64 draws and arithmetic, reusing their buffer.
            transformed = grain
            np.add(image, grain, out=transformed)
        elif image.ndim == 3:
            result = np.empty(image.shape, dtype=image.dtype)
            has_alpha = image.shape[2] in (2, 4)
            channels = image.shape[2] - int(has_alpha)
            scratch = None if image.dtype == np.float64 else np.empty_like(grain)
            for channel in range(channels):
                dest = result[..., channel]
                values = dest if scratch is None else scratch
                np.add(image[..., channel], grain, out=values)
                np.clip(values, low, high, out=values)
                if scratch is not None:
                    np.copyto(dest, values, casting="unsafe")
            if has_alpha:
                result[..., -1] = image[..., -1]
            return result
        else:
            transformed = np.empty(image.shape, dtype=np.float64)
            np.add(image, grain[..., None], out=transformed)
        np.clip(transformed, low, high, out=transformed)
        return transformed.astype(image.dtype, copy=False)
