
import cv2
import numpy as np
from ultralytics import YOLOE
from .geometry import roi_candidate, validate_quad


class WhiteboardDetector:
    """Detect a whiteboard using a pretrained YOLOE model."""

    def __init__(
        self,
        model_path="yoloe-26n-seg.pt",
        device="cpu",
        confidence=0.20
    ):
        self.device = device
        self.confidence = confidence

        # Load the pretrained model only once.
        self.model = YOLOE(model_path)
        self.model.set_classes(["whiteboard"])

    def detect_mask(self, image):
        """
        Return the predicted whiteboard mask and bounding box.

        Returns (mask, bbox) or (None, None).
        """
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")

        result = self.model.predict(
            source=image,
            conf=self.confidence,
            device=self.device,
            retina_masks=True,
            verbose=False
        )[0]

        if (
            result.boxes is None
            or len(result.boxes) == 0
            or result.masks is None
        ):
            return None, None

        # Select the detection with highest confidence.
        confidences = result.boxes.conf.cpu().numpy()
        index = int(np.argmax(confidences))

        mask = result.masks.data[index].cpu().numpy()

        if mask.shape != image.shape[:2]:
            mask = cv2.resize(
                mask,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

        mask = (mask > 0.5).astype(np.uint8) * 255

        bbox = result.boxes.xyxy[index].cpu().numpy()

        return mask, bbox
    
    
    def detect_corners(self, image):
        """Detect whiteboard corners and evaluate the result."""

        mask, bbox = self.detect_mask(image)

        if mask is None:
            return None, "no_board", {}

        corners, edges, debug, method, metadata = roi_candidate(
            image, mask, bbox
        )

        if corners is None:
            return None, f"review_{method}", metadata

        valid, status, metrics = validate_quad(
            corners, mask, image
        )

        return corners, status, metrics

