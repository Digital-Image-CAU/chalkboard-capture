"""Neural-network baseline: pretrained person segmentation as a mask function.

Owner: data / evaluation

Model: torchvision DeepLabV3 pretrained on COCO with the 21 Pascal VOC labels
(class 15 = person). It is only a comparison point for our classical instructor
mask: same pipeline, same accumulation, same metrics, only the mask changes.
torch is imported inside the class so the rest of the package runs without it.
"""

from __future__ import annotations

import numpy as np

PERSON_CLASS = 15  # Pascal VOC label index
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKBONES = ("resnet50", "resnet101", "mobilenet_v3_large")


class PersonSegmenter:
    """Same interface as InstructorMasker: frame (H, W, 3) -> bool mask (H, W).

    `frame` is RGB float32 in [0, 1]; the mask is True on the instructor.

    backbone   one of BACKBONES (resnet50: good masks, mobilenet_v3_large: fast).
    device     "cpu", "cuda", "mps" or "auto" (first available of cuda, mps, cpu).
    max_side   the frame is resized so its longer side is at most this many pixels
               before inference, and the scores are resized back (520 is the size
               the weights were evaluated at; None keeps the full resolution).
    dilate     safety margin in pixels added around the person (0 = raw network mask).
    model      an already built network returning {"out": (1, C, h, w)}; used by the
               tests to avoid downloading the weights.
    """

    def __init__(
        self,
        device: str = "auto",
        backbone: str = "resnet50",
        max_side: int | None = 520,
        dilate: int = 0,
        model=None,
    ) -> None:
        import torch

        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}, got {backbone!r}")
        if max_side is not None and max_side < 32:
            raise ValueError("max_side must be at least 32 pixels")
        if dilate < 0:
            raise ValueError("dilate must be >= 0")
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.backbone = backbone
        self.max_side = max_side
        self.dilate = dilate
        self._torch = torch
        self._model = (model if model is not None else self._load(backbone)).to(device).eval()
        self._mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @staticmethod
    def _load(backbone: str):
        from torchvision.models import segmentation as seg

        builders = {
            "resnet50": (seg.deeplabv3_resnet50, seg.DeepLabV3_ResNet50_Weights),
            "resnet101": (seg.deeplabv3_resnet101, seg.DeepLabV3_ResNet101_Weights),
            "mobilenet_v3_large": (
                seg.deeplabv3_mobilenet_v3_large,
                seg.DeepLabV3_MobileNet_V3_Large_Weights,
            ),
        }
        build, weights = builders[backbone]
        return build(weights=weights.COCO_WITH_VOC_LABELS_V1)

    def _scores(self, frame: np.ndarray):
        """Class scores (1, C, H, W) at the frame resolution, as a torch tensor."""
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected an RGB frame (H, W, 3), got {frame.shape}")
        torch = self._torch
        resize = torch.nn.functional.interpolate
        height, width = frame.shape[:2]
        x = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32))
        x = x.to(self.device).permute(2, 0, 1).unsqueeze(0)
        if self.max_side is not None and max(height, width) > self.max_side:
            scale = self.max_side / max(height, width)
            size = (max(1, round(height * scale)), max(1, round(width * scale)))
            x = resize(x, size=size, mode="bilinear", align_corners=False)
        x = (x.clamp(0.0, 1.0) - self._mean) / self._std
        scores = self._model(x)["out"]
        return resize(scores, size=(height, width), mode="bilinear", align_corners=False)

    def person_probability(self, frame: np.ndarray) -> np.ndarray:
        """Per-pixel probability of the person class, float32 (H, W) in [0, 1]."""
        with self._torch.inference_mode():
            prob = self._scores(frame).softmax(dim=1)[0, PERSON_CLASS]
        return prob.cpu().numpy().astype(np.float32)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            mask = (self._scores(frame).argmax(dim=1, keepdim=True) == PERSON_CLASS).float()
            if self.dilate > 0:
                mask = torch.nn.functional.max_pool2d(
                    mask, kernel_size=2 * self.dilate + 1, stride=1, padding=self.dilate
                )
        return mask[0, 0].cpu().numpy() > 0.5
