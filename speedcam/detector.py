"""Finds vehicles in a video frame."""
import cv2
import numpy as np


def join_pieces(boxes, gap=0.45):
    """Join boxes that belong to one vehicle, one above the other.

    Dark windows can hide a strip of the car. gap is the largest strip to
    bridge, as a share of the vehicle's width.
    """
    boxes = [np.asarray(b, float) for b in boxes]
    joined = True
    while joined:
        joined = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                across = min(a[2], b[2]) - max(a[0], b[0])
                along = max(a[1], b[1]) - min(a[3], b[3])
                if across > 0.6 * min(a[2] - a[0], b[2] - b[0]) and along < gap * max(a[2] - a[0], b[2] - b[0]):
                    boxes[i] = np.r_[np.minimum(a[:2], b[:2]), np.maximum(a[2:], b[2:])]
                    del boxes[j]
                    joined = True
                    break
            if joined:
                break
    return boxes


class MotionDetector:
    """Finds anything that moves. Needs no training, only a fixed camera."""

    def __init__(self, min_area=2500, scale=0.5, warm_up=50):
        self.min_area, self.scale = min_area, scale
        self.waiting = warm_up  # frames spent learning the empty road
        self.background = cv2.createBackgroundSubtractorMOG2(500, 32, detectShadows=True)

    def __call__(self, frame):
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        mask = (self.background.apply(small) > 200).astype(np.uint8)  # drops shadows
        if self.waiting > 0:
            self.waiting -= 1
            return [], []
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((17, 5), np.uint8))
        shapes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for shape in shapes:
            x, y, w, h = cv2.boundingRect(shape)
            boxes.append(np.array([x, y, x + w, y + h]) / self.scale)
        boxes = [b for b in join_pieces(boxes) if (b[2] - b[0]) * (b[3] - b[1]) >= self.min_area]
        return boxes, ["vehicle"] * len(boxes)


class CNNDetector:
    """Faster R-CNN trained on COCO. Recognizes four kinds of vehicle."""

    CLASSES = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}

    def __init__(self, min_score=0.6, pretrained=True):
        import torch
        from torchvision.models import detection

        self.torch, self.min_score = torch, min_score
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        options = {"weights": "DEFAULT"} if pretrained else {"weights": None, "weights_backbone": None}
        self.model = detection.fasterrcnn_mobilenet_v3_large_fpn(**options).to(self.device).eval()

    def __call__(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)
        with self.torch.no_grad():
            found = self.model([image])[0]
        boxes, labels = [], []
        for box, label, score in zip(found["boxes"], found["labels"], found["scores"]):
            if score >= self.min_score and int(label) in self.CLASSES:
                boxes.append(box.cpu().numpy())
                labels.append(self.CLASSES[int(label)])
        return boxes, labels


DETECTORS = {"cnn": CNNDetector, "motion": MotionDetector}
