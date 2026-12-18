"""OpenCV DNN wrappers for the ONNX exports documented in README.md."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class Image:
    """The input tensor and the information needed to undo its letterbox."""

    blob: np.ndarray
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    @classmethod
    def prepare(cls, pixels, size, preprocess, *, fill, centered=True,
                interpolation=cv2.INTER_LINEAR, round_size=True):
        height, width = pixels.shape[:2]
        scale = min(size / width, size / height)
        to_int = round if round_size else int
        resized_width = max(1, to_int(width * scale))
        resized_height = max(1, to_int(height * scale))
        left = (size - resized_width) // 2 if centered else 0
        top = (size - resized_height) // 2 if centered else 0
        canvas = np.full((size, size, 3), fill, dtype=np.uint8)
        resized = cv2.resize(pixels, (resized_width, resized_height), interpolation=interpolation)
        canvas[top:top + resized_height, left:left + resized_width] = resized
        blob = cv2.dnn.blobFromImage(preprocess(canvas))
        return cls(blob, width, height, resized_width, resized_height, left, top)

    def restore_boxes(self, boxes):
        boxes = boxes.copy()
        boxes[:, 0::2] = (boxes[:, 0::2] - self.left) * (self.width / self.resized_width)
        boxes[:, 1::2] = (boxes[:, 1::2] - self.top) * (self.height / self.resized_height)
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, self.width)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, self.height)
        return boxes


def read_classnames(path):
    names = tuple(line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
                  if line.strip())
    if not names or len({name.casefold() for name in names}) != len(names):
        raise ValueError(f"{path}: class names must be nonempty and unique")
    return names


def center_to_corners(center, size):
    half_size = size / 2
    return np.column_stack((center - half_size, center + half_size))


def grid(size, stride):
    x, y = np.meshgrid(np.arange(size // stride), np.arange(size // stride))
    return np.column_stack((x.ravel(), y.ravel())).astype(np.float32)


class ModelWrapper(ABC):
    def __init__(self, path, classnames, confidence, nms_iou, class_name=None):
        if not path.is_file():
            raise FileNotFoundError(f"{path}: ONNX weights are missing. See README.md.")
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.output_names = self.net.getUnconnectedOutLayersNames()
        self.classnames = classnames
        self.confidence = confidence
        self.nms_iou = nms_iou
        allowed = None if class_name is None else [
            i for i, name in enumerate(classnames) if name.casefold() == class_name.casefold()
        ]
        if allowed == []:
            raise ValueError(f"Unknown class {class_name!r}; check the class names file.")
        self.class_index = allowed[0] if allowed else None

    @abstractmethod
    def prepare(self, pixels):
        pass

    def set_input(self, image):
        self.net.setInput(image.blob)

    def inference(self):
        return self.net.forward(self.output_names)

    @abstractmethod
    def decode(self, outputs):
        """Return corner coordinates and a confidence per box and class."""

    def process_output(self, outputs, image):
        boxes, scores = self.decode(outputs)
        if scores.shape != (len(boxes), len(self.classnames)):
            raise ValueError(f"Unexpected score shape {scores.shape} for {len(self.classnames)} classes")

        if self.class_index is None:
            class_ids = scores.argmax(axis=1)
        else:
            class_ids = np.full(len(scores), self.class_index, dtype=np.intp)
        confidences = scores[np.arange(len(scores)), class_ids]
        valid = (np.isfinite(confidences) & (confidences >= self.confidence)
                 & np.isfinite(boxes).all(axis=1))
        boxes = image.restore_boxes(boxes[valid])
        confidences, class_ids = confidences[valid], class_ids[valid]

        sizes = boxes[:, 2:] - boxes[:, :2]
        valid = (sizes > 0).all(axis=1)
        boxes, sizes = boxes[valid], sizes[valid]
        confidences, class_ids = confidences[valid], class_ids[valid]
        if not len(boxes):
            return []

        box_xywh = np.column_stack((boxes[:, :2], sizes))
        # Confidence has already been filtered; this preserves its inclusive threshold.
        indices = cv2.dnn.NMSBoxesBatched(box_xywh.tolist(), confidences.tolist(),
                                         class_ids.tolist(), 0.0, self.nms_iou)
        return [
            Detection(self.classnames[class_ids[i]], float(confidences[i]), tuple(map(float, boxes[i])))
            for i in np.asarray(indices, dtype=np.intp).ravel()
        ]

    def detect(self, pixels):
        image = self.prepare(pixels)
        self.set_input(image)
        return self.process_output(self.inference(), image)

    @staticmethod
    def draw_rectangles(pixels, detections):
        result = pixels.copy()
        height, width = result.shape[:2]
        for detection in detections:
            x1, y1, x2, y2 = map(round, detection.box)
            x1, x2 = min(x1, width - 1), min(x2, width - 1)
            y1, y2 = min(y1, height - 1), min(y2, height - 1)
            color = (50, 220, 50)
            label = f"{detection.class_name} {detection.confidence:.2f}"
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            text_y = max(y1 - baseline, text_height + 1)
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(result, (x1, text_y - text_height - 1),
                          (x1 + text_width + 2, text_y + baseline), color, cv2.FILLED)
            cv2.putText(result, label, (x1 + 1, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return result


class YOLOv5n(ModelWrapper):
    def prepare(self, pixels):
        def preprocess(canvas):
            return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255

        return Image.prepare(pixels, 640, preprocess, fill=114)

    def decode(self, outputs):
        if len(outputs) != 1 or outputs[0].ndim != 3 or outputs[0].shape[0] != 1:
            raise ValueError("Expected the single decoded output of the YOLOv5n v7.0 ONNX export")
        rows = outputs[0][0]
        return center_to_corners(rows[:, :2], rows[:, 2:4]), rows[:, 4:5] * rows[:, 5:]


class YOLOX(ModelWrapper):
    size = 640
    strides = (8, 16, 32)

    def __init__(self, *args):
        super().__init__(*args)
        grids = [grid(self.size, stride) for stride in self.strides]
        self.grid = np.concatenate(grids)
        self.steps = np.concatenate([
            np.full((len(points), 1), stride, dtype=np.float32)
            for points, stride in zip(grids, self.strides)
        ])

    def prepare(self, pixels):
        return Image.prepare(pixels, self.size, lambda canvas: canvas, fill=114,
                             centered=False, round_size=False)

    def decode(self, outputs):
        if len(outputs) != 1 or outputs[0].ndim != 3 or outputs[0].shape[:2] != (1, len(self.grid)):
            raise ValueError("Expected the raw YOLOX output for strides 8, 16, and 32")
        rows = outputs[0][0]
        centers = (rows[:, :2] + self.grid) * self.steps
        sizes = np.exp(rows[:, 2:4]) * self.steps
        return center_to_corners(centers, sizes), rows[:, 4:5] * rows[:, 5:]


class NanoDet(ModelWrapper):
    size = 416
    strides = (8, 16, 32, 64)
    bins = np.arange(8, dtype=np.float32)
    mean = np.array([103.53, 116.28, 123.675], dtype=np.float32)
    std = np.array([57.375, 57.12, 58.395], dtype=np.float32)

    def prepare(self, pixels):
        def preprocess(canvas):
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            return (rgb - self.mean) / self.std

        return Image.prepare(pixels, self.size, preprocess, fill=0,
                             interpolation=cv2.INTER_AREA, round_size=False)

    def decode(self, outputs):
        # Pair classification and regression heads by the number of grid cells.
        tensors = {}
        for output in outputs:
            rows = output[0] if output.ndim == 3 and output.shape[0] == 1 else output
            if rows.ndim != 2 or rows.shape in tensors:
                raise ValueError(f"Unexpected NanoDet output shape {output.shape}")
            tensors[rows.shape] = rows

        boxes, class_scores = [], []
        for stride in self.strides:
            cell_count = (self.size // stride) ** 2
            scores = tensors.pop((cell_count, len(self.classnames)), None)
            logits = tensors.pop((cell_count, 4 * len(self.bins)), None)
            if scores is None and logits is None:
                continue
            if scores is None or logits is None:
                raise ValueError(f"Missing NanoDet head for stride {stride}")
            centers = grid(self.size, stride) * stride + (stride - 1) / 2
            logits = logits.reshape(-1, 4, len(self.bins))
            probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            distances = (probabilities @ self.bins) * stride
            boxes.append(np.column_stack((centers - distances[:, :2], centers + distances[:, 2:])))
            class_scores.append(scores)

        if tensors or not boxes:
            raise ValueError("Unexpected outputs for the OpenCV Zoo NanoDet export")
        return np.concatenate(boxes), np.concatenate(class_scores)


MODELS = {"yolov5n": YOLOv5n, "yolox": YOLOX, "nanodet": NanoDet}
