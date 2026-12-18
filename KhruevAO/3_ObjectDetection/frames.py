"""Read images and stream frame batches from directories and videos."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import math
import re

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_CODECS = {".avi": "MJPG", ".mp4": "mp4v"}


def read_image(path):
    data = path.read_bytes()
    pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if pixels is None:
        raise ValueError(f"Cannot decode image: {path}")
    return pixels


def write_image(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix.lower(), pixels)
    if not success:
        raise OSError(f"Cannot encode image: {path}")
    path.write_bytes(encoded.tobytes())


@dataclass(frozen=True)
class Frame:
    number: int
    name: str
    pixels: np.ndarray


class FrameReader(ABC):
    fps = 25.0

    @staticmethod
    def create(source, frame_start):
        if source.is_dir():
            return DirectoryFrameReader(source, frame_start)
        if source.is_file():
            return VideoFrameReader(source, frame_start)
        raise FileNotFoundError(source)

    @abstractmethod
    def __iter__(self):
        pass

    def read_batches(self, batch_size):
        frames = iter(self)
        while batch := list(islice(frames, batch_size)):
            yield batch

    def release(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


class DirectoryFrameReader(FrameReader):
    def __init__(self, source, frame_start):
        paths = [path for path in source.iterdir()
                 if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
        if not paths:
            raise ValueError(f"No images found in {source}")

        suffixes = [re.search(r"[0-9]+$", path.stem) for path in paths]
        if all(suffixes):
            numbers = [int(suffix[0]) for suffix in suffixes]
            if len(set(numbers)) != len(numbers):
                raise ValueError(f"Duplicate numeric frame IDs in {source}")
            self.files = sorted(zip(numbers, paths))
        else:
            self.files = list(enumerate(sorted(paths), frame_start))

    def __iter__(self):
        for number, path in self.files:
            yield Frame(number, path.name, read_image(path))


class VideoFrameReader(FrameReader):
    def __init__(self, source, frame_start):
        self.capture = cv2.VideoCapture(str(source))
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError(f"Cannot open video: {source}")
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        if math.isfinite(fps) and fps > 0:
            self.fps = fps
        self.frame_start = frame_start

    def __iter__(self):
        number = self.frame_start
        while True:
            success, pixels = self.capture.read()
            if not success:
                return
            yield Frame(number, f"{number:06d}.jpg", pixels)
            number += 1

    def release(self):
        self.capture.release()


class FrameWriter(ABC):
    @staticmethod
    def create(output, source, fps):
        if output.resolve() == source.resolve():
            raise ValueError("Input and output must have different paths.")
        suffix = output.suffix.lower()
        if suffix in VIDEO_CODECS and not output.is_dir():
            return VideoFrameWriter(output, fps)
        if output.is_dir() or not suffix:
            return DirectoryFrameWriter(output)
        raise ValueError("Frame output must be a directory, .mp4, or .avi")

    @abstractmethod
    def write(self, frame, pixels):
        pass

    def write_batch(self, frames):
        for frame, pixels in frames:
            self.write(frame, pixels)

    def write_all(self, batches):
        for batch in batches:
            self.write_batch(batch)

    def release(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


class DirectoryFrameWriter(FrameWriter):
    def __init__(self, path):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)

    def write(self, frame, pixels):
        write_image(self.path / frame.name, pixels)


class VideoFrameWriter(FrameWriter):
    def __init__(self, path, fps):
        self.path = path
        self.fps = fps
        self.writer = None
        self.size = None

    def write(self, frame, pixels):
        size = pixels.shape[1], pixels.shape[0]
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            codec = cv2.VideoWriter_fourcc(*VIDEO_CODECS[self.path.suffix.lower()])
            self.writer = cv2.VideoWriter(str(self.path), codec, self.fps, size)
            if not self.writer.isOpened():
                raise OSError(f"Cannot open output video: {self.path}")
            self.size = size
        if size != self.size:
            raise ValueError(f"Frame {frame.number} has size {size}, expected {self.size}")
        self.writer.write(pixels)

    def release(self):
        if self.writer is not None:
            self.writer.release()
