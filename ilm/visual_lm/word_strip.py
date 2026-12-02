"""Optical sequence reader for proportional English print."""

import cv2
import numpy as np
import torch
from torch import nn


def normalize_strip(gray):
    """Cut surrounding paper, preserve aspect ratio and left-align ink for CTC."""
    paper = np.percentile(gray, 94)
    ink = np.clip(paper - gray.astype(np.float32), 0, 255)
    if ink.max() < 15:
        return np.zeros((32, 192), np.uint8)
    ink = ink * 255 / ink.max()
    yy, xx = np.where(ink > 74)
    if not len(xx):
        return np.zeros((32, 192), np.uint8)
    ink = ink[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
    h, w = ink.shape
    scale = min(23 / h, 186 / w)
    small = cv2.resize(
        ink,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    out = np.zeros((32, 192), np.uint8)
    y = (32 - small.shape[0]) // 2
    out[y : y + small.shape[0], 3 : 3 + small.shape[1]] = small.astype(np.uint8)
    return out


class WordStrip(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, 3, 1, 1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 80, 3, 1, 1),
            nn.BatchNorm2d(80),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(80, 96, (4, 1)),
            nn.BatchNorm2d(96),
            nn.ReLU(),
        )
        self.sequence = nn.GRU(96, 96, bidirectional=True, batch_first=True)
        self.letter = nn.Linear(192, 27)

    def forward(self, images):
        inputs = self.visual(images).squeeze(2).transpose(1, 2).contiguous()
        encoded, _ = self.sequence(inputs)
        return self.letter(encoded)

    @torch.inference_mode()
    def symbols(self, images):
        ids = self(images).argmax(-1).cpu().tolist()
        return [
            [k for j, k in enumerate(row) if k and (j == 0 or row[j - 1] != k)]
            for row in ids
        ]

    def spell(self, images):
        return ["".join(chr(96 + k) for k in row) for row in self.symbols(images)]
