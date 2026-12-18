"""Evaluate detections with one-to-one IoU matching per frame."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import math


@dataclass
class FrameStats:
    tp: int = 0
    fp: int = 0
    fn: int = 0


def load_ground_truth(path, class_name):
    ground_truth = defaultdict(list)
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, start=1):
            parts = line.partition("#")[0].split()
            if not parts:
                continue
            try:
                frame_id, label, *coords = parts
                frame_id = int(frame_id)
                x1, y1, x2, y2 = map(float, coords)
                if (frame_id < 0 or not all(map(math.isfinite, (x1, y1, x2, y2)))
                        or x1 >= x2 or y1 >= y2):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: expected frame_id class x1 y1 x2 y2") from exc
            if label.casefold() == class_name.casefold():
                ground_truth[frame_id].append((x1, y1, x2, y2))

    if not ground_truth:
        raise ValueError(f"{path}: no ground-truth boxes for class {class_name!r}")
    return dict(ground_truth)


def intersection_over_union(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def calculate_frame_stats(detections, reference_boxes, iou_threshold):
    unmatched = dict(enumerate(reference_boxes))
    stats = FrameStats()
    for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
        best_match, overlap = max(
            ((index, intersection_over_union(detection.box, box)) for index, box in unmatched.items()),
            key=lambda pair: pair[1], default=(-1, 0),
        )
        if overlap >= iou_threshold:
            del unmatched[best_match]
            stats.tp += 1
        else:
            stats.fp += 1
    stats.fn = len(unmatched)
    return stats


def calculate_metrics(stats):
    positives = stats.tp + stats.fn
    predictions = stats.tp + stats.fp
    return {
        **asdict(stats),
        "tpr": stats.tp / positives if positives else 0.0,
        "fdr": stats.fp / predictions if predictions else 0.0,
    }


def evaluate_dataset(results, ground_truth, iou_threshold):
    totals = FrameStats()
    seen = set()
    for frame, detections in results:
        stats = calculate_frame_stats(detections, ground_truth.get(frame.number, ()), iou_threshold)
        totals.tp += stats.tp
        totals.fp += stats.fp
        totals.fn += stats.fn
        seen.add(frame.number)

    missing = sorted(ground_truth.keys() - seen)
    if missing:
        raise ValueError(f"{len(missing)} annotated frames are missing from the input "
                         f"(first IDs: {missing[:5]}). Check the source and frame numbering.")
    return {"frames": len(seen), **calculate_metrics(totals)}
