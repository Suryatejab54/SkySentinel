"""Shared pytest fixtures for SkySentinel automated tests."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import Config
from src.db import connect


@pytest.fixture
def video_clip(tmp_path) -> Path:
    """Create a real 10-second, 10-fps AVI video clip with distinct colored frames."""
    path = tmp_path / "security_clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (128, 96))
    for idx in range(100):
        frame = np.zeros((96, 128, 3), dtype=np.uint8)
        frame[:, :, 0] = (idx * 2) % 255
        frame[:, :, 1] = 40
        frame[:, :, 2] = 20
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def long_video_clip(tmp_path) -> Path:
    """Create a real 70-second, 2-fps AVI clip (140 frames -> >60 frames when sampled every 1s)."""
    path = tmp_path / "long_clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 2, (64, 48))
    for idx in range(140):
        frame = np.full((48, 64, 3), (idx % 200) + 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def cfg() -> Config:
    return Config()


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def data_dir(tmp_path) -> Path:
    d = tmp_path / "skysentinel_data"
    d.mkdir(parents=True, exist_ok=True)
    return d
