"""Neural-network baseline: pretrained person segmentation as a mask function.

Owner: data / evaluation

Suggested model: torchvision DeepLabV3 (COCO/VOC labels, class 15 = person).
torch is imported inside the class so the rest of the package runs without it.
"""

from __future__ import annotations

import numpy as np


class PersonSegmenter:
    """Same interface as InstructorMasker: frame (H, W, 3) -> bool mask (H, W)."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError
