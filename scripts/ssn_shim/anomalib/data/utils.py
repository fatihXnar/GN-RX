"""anomalib 0.7 anomalib.data.utils: the names SuperSimpleNet imports."""
from enum import Enum

import cv2
import numpy as np


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class LabelName(int, Enum):
    NORMAL = 0
    ABNORMAL = 1


class InputNormalizationMethod(str, Enum):
    NONE = "none"
    IMAGENET = "imagenet"


def read_image(path, image_size=None) -> np.ndarray:
    """As anomalib 0.7: cv2.imread, BGR -> RGB, optional resize to (h, w)."""
    image = cv2.imread(str(path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image_size is not None:
        h, w = (image_size, image_size) if isinstance(image_size, int) else image_size
        image = cv2.resize(image, dsize=(w, h), interpolation=cv2.INTER_AREA)
    return image


def download_and_extract(*a, **k):
    raise NotImplementedError("anomalib shim: download the dataset by hand")


class DownloadInfo:
    def __init__(self, *a, **k):
        raise NotImplementedError("anomalib shim")
