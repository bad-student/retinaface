"""WIDER FACE 5-landmark dataset & RetinaFace data augmentation.

Reads original RetinaFace label.txt + WIDER_train/images directly (no YOLO conversion needed!).
Unified preprocessing across train / eval / detect / ONNX:
  BGR -> RGB, float32 / 255.0, HWC -> CHW.
"""

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def preprocess_image(img_bgr: np.ndarray) -> np.ndarray:
    """Shared preprocessing for training, evaluation, inference, and ONNX export."""
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def _matrix_iof(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, np.newaxis, :2], b[:, :2])
    rb = np.minimum(a[:, np.newaxis, 2:], b[:, 2:])
    area_i = np.prod(rb - lt, axis=2) * (lt < rb).all(axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    return area_i / np.maximum(area_a[:, np.newaxis], 1.0)


def _crop(image, boxes, labels, landm, img_dim):
    height, width, _ = image.shape
    pad_image_flag = True

    for _ in range(250):
        pre_scale = random.choice([0.3, 0.45, 0.6, 0.8, 1.0]) if random.uniform(0, 1) > 0.2 else 1.0
        short_side = min(width, height)
        w = int(pre_scale * short_side)
        h = w

        l = 0 if width == w else random.randrange(width - w)
        t = 0 if height == h else random.randrange(height - h)
        roi = np.array((l, t, l + w, t + h))

        value = _matrix_iof(boxes, roi[np.newaxis])
        if not (value >= 1).any():
            continue

        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        mask_a = np.logical_and(roi[:2] < centers, centers < roi[2:]).all(axis=1)
        boxes_t = boxes[mask_a].copy()
        labels_t = labels[mask_a].copy()
        landms_t = landm[mask_a].copy().reshape([-1, 5, 2])

        if boxes_t.shape[0] == 0:
            continue

        image_t = image[roi[1]:roi[3], roi[0]:roi[2]]
        boxes_t[:, :2] = np.maximum(boxes_t[:, :2], roi[:2]) - roi[:2]
        boxes_t[:, 2:] = np.minimum(boxes_t[:, 2:], roi[2:]) - roi[:2]

        landms_t[:, :, :2] = landms_t[:, :, :2] - roi[:2]
        roi_wh = roi[2:] - roi[:2]
        # Drop landmark supervision if any landmark of a labeled face falls outside the crop
        # instead of clamping it onto the image border (which distorts facial geometry).
        out_of_bounds = (
            (landms_t[:, :, 0] < 0) | (landms_t[:, :, 0] > roi_wh[0]) |
            (landms_t[:, :, 1] < 0) | (landms_t[:, :, 1] > roi_wh[1])
        ).any(axis=1)
        labels_t[(labels_t > 0) & out_of_bounds] = -1.0
        landms_t = landms_t.reshape([-1, 10])

        # Reject tiny faces (< 16px after resize)
        b_w_t = (boxes_t[:, 2] - boxes_t[:, 0] + 1) / w * img_dim
        b_h_t = (boxes_t[:, 3] - boxes_t[:, 1] + 1) / h * img_dim
        mask_b = np.minimum(b_w_t, b_h_t) > 16.0
        boxes_t = boxes_t[mask_b]
        labels_t = labels_t[mask_b]
        landms_t = landms_t[mask_b]

        if boxes_t.shape[0] == 0:
            continue

        pad_image_flag = False
        return image_t, boxes_t, labels_t, landms_t, pad_image_flag
    return image, boxes, labels, landm, pad_image_flag


def _distort(image: np.ndarray) -> np.ndarray:
    image = image.copy()

    def _convert(img, alpha=1.0, beta=0.0):
        tmp = img.astype(np.float32) * alpha + beta
        return np.clip(tmp, 0, 255).astype(np.uint8)

    if random.randrange(2):
        image = _convert(image, beta=random.uniform(-32, 32))
    if random.randrange(2):
        image = _convert(image, alpha=random.uniform(0.5, 1.5))
    if random.randrange(2):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = _convert(hsv[:, :, 1], alpha=random.uniform(0.5, 1.5))
        if random.randrange(2):
            h = hsv[:, :, 0].astype(np.int32) + random.randint(-18, 18)
            hsv[:, :, 0] = (h % 180).astype(np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return image


def _pad_to_square(image: np.ndarray, pad_image_flag: bool) -> np.ndarray:
    if not pad_image_flag:
        return image
    h, w, _ = image.shape
    if h == w:
        return image
    side = max(h, w)
    out = np.full((side, side, 3), (104, 117, 123), dtype=image.dtype)
    out[:h, :w] = image
    return out


def _mirror(image, boxes, landms):
    _, width, _ = image.shape
    if random.randrange(2):
        image = image[:, ::-1].copy()
        boxes = boxes.copy()
        boxes[:, 0::2] = width - boxes[:, 2::-2]

        landms = landms.copy()
        landms = landms.reshape([-1, 5, 2])
        landms[:, :, 0] = width - landms[:, :, 0]
        # Swap left/right eyes (0<->1) and left/right mouth corners (3<->4)
        landms = landms[:, [1, 0, 2, 4, 3], :].reshape([-1, 10])
    return image, boxes, landms


class Preproc:
    def __init__(self, img_dim: int = 640):
        self.img_dim = img_dim

    def __call__(self, image: np.ndarray, targets: np.ndarray):
        boxes = targets[:, :4].copy()
        labels = targets[:, -1].copy()
        landm = targets[:, 4:14].copy()

        image_t, boxes_t, labels_t, landm_t, pad_flag = _crop(image, boxes, labels, landm, self.img_dim)
        image_t = _distort(image_t)
        image_t = _pad_to_square(image_t, pad_flag)
        image_t, boxes_t, landm_t = _mirror(image_t, boxes_t, landm_t)

        h, w, _ = image_t.shape
        interp = random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_NEAREST])
        image_t = cv2.resize(image_t, (self.img_dim, self.img_dim), interpolation=interp)

        boxes_t[:, 0::2] /= w
        boxes_t[:, 1::2] /= h
        landm_t[:, 0::2] /= w
        landm_t[:, 1::2] /= h

        targets_t = np.hstack((boxes_t, landm_t, labels_t[:, np.newaxis])).astype(np.float32)
        return preprocess_image(image_t), targets_t


class WiderFaceDetection(Dataset):
    """Reads RetinaFace train/label.txt + images/ directly."""

    def __init__(self, txt_path: str, preproc=None):
        self.preproc = preproc
        self.imgs_path = []
        self.words = []

        if not os.path.isfile(txt_path):
            raise FileNotFoundError(f'Missing annotation file: {txt_path}')

        img_root = os.path.join(os.path.dirname(txt_path), 'images')
        labels = []
        with open(txt_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith('#'):
                    if self.imgs_path:
                        self.words.append(labels)
                        labels = []
                    rel = line[1:].strip()
                    self.imgs_path.append(os.path.join(img_root, rel))
                else:
                    labels.append([float(x) for x in line.split()])
        if self.imgs_path:
            self.words.append(labels)
        if len(self.words) != len(self.imgs_path):
            raise ValueError(f'{txt_path}: {len(self.imgs_path)} image headers but {len(self.words)} annotation blocks')

        # Validate the annotation layout once: landmark supervision silently disappears if the
        # label file does not use the RetinaFace "4 box + 5*(x y score)" format (>= 18 values)
        # or if all landmark coordinates are marked missing (-1).
        self.num_faces = sum(len(w) for w in self.words)
        self.num_faces_with_landm = sum(
            1 for w in self.words for row in w if len(row) >= 18 and row[4] >= 0
        )
        if self.num_faces == 0:
            raise ValueError(f'{txt_path}: no face annotations parsed')
        print(f'[Data] {len(self.imgs_path)} images | {self.num_faces} faces | '
              f'{self.num_faces_with_landm} with 5-pt landmarks | '
              f'{self.num_faces - self.num_faces_with_landm} without')
        if self.num_faces_with_landm == 0:
            raise ValueError(
                f'{txt_path}: none of the {self.num_faces} rows carry valid 5-point landmarks. '
                'The RetinaFace label.txt must store "x y w h" plus 5 x (x y score) per face '
                '(>= 18 numbers, non-negative landmark coords), otherwise landmark training would be silently disabled.'
            )

    def __len__(self):
        return len(self.imgs_path)

    def __getitem__(self, index: int):
        img = cv2.imread(self.imgs_path[index])
        if img is None:
            raise FileNotFoundError(f'Failed to read image: {self.imgs_path[index]}')

        labels = self.words[index]
        annotations = []
        for label in labels:
            if len(label) < 4 or label[2] <= 0 or label[3] <= 0:
                continue
            ann = np.zeros(15, dtype=np.float32)
            ann[0] = label[0]
            ann[1] = label[1]
            ann[2] = label[0] + label[2]
            ann[3] = label[1] + label[3]
            if len(label) >= 18:
                ann[4:14] = [
                    label[4], label[5],
                    label[7], label[8],
                    label[10], label[11],
                    label[13], label[14],
                    label[16], label[17],
                ]
                ann[14] = -1.0 if ann[4] < 0 else 1.0
            else:
                ann[4:14] = -1.0
                ann[14] = -1.0
            annotations.append(ann)

        if not annotations:
            # Keep the aspect ratio: pad to square first, then resize (same as the crop path).
            if self.preproc is not None:
                img = _pad_to_square(img, True)
                img = cv2.resize(img, (self.preproc.img_dim, self.preproc.img_dim),
                                 interpolation=cv2.INTER_LINEAR)
            return torch.from_numpy(preprocess_image(img)), np.zeros((0, 15), dtype=np.float32)

        target = np.stack(annotations, axis=0)
        if self.preproc is not None:
            img_t, target = self.preproc(img, target)
            return torch.from_numpy(img_t), target
        return torch.from_numpy(preprocess_image(img)), target


def detection_collate(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [torch.from_numpy(b[1]).float() for b in batch]
    return imgs, targets
