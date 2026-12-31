# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#
# Derived from FoundationPose; see LICENSE. For research and evaluation only.
"""The refiner and the scorer. The names of the layers have to match the released weights."""
import math

import torch
from torch import nn

WIDTH = 512  # of the features


class ConvBNReLU(nn.Module):
    def __init__(self, inputs, outputs, kernel_size, stride):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(inputs, outputs, kernel_size, stride, (kernel_size - 1) // 2),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class ResnetBasicBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.conv1 = nn.Conv2d(size, size, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(size)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(size, size, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(size)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(out)) + x)


class PositionalEmbedding(nn.Module):
    def __init__(self, size, longest):
        super().__init__()
        position = torch.arange(longest).float()[:, None]
        scale = torch.exp(torch.arange(0, size, 2).float() * -(math.log(10000.0) / size))
        table = torch.zeros(longest, size)
        table[:, 0::2] = torch.sin(position * scale)
        table[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("pe", table[None])

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


def _single_encoder():
    return nn.Sequential(ConvBNReLU(6, 64, 7, 2), ConvBNReLU(64, 128, 3, 2), ResnetBasicBlock(128), ResnetBasicBlock(128))


def _pair_encoder():
    return nn.Sequential(ResnetBasicBlock(256), ResnetBasicBlock(256), ConvBNReLU(256, WIDTH, 3, 2),
                         ResnetBasicBlock(WIDTH), ResnetBasicBlock(WIDTH))


def _encode_pairs(encode_one, encode_pair, rendered, seen):
    """batch x places x features"""
    one = encode_one(torch.cat([rendered, seen]))
    pair = encode_pair(torch.cat(one.chunk(2), dim=1))
    return pair.flatten(2).permute(0, 2, 1)


class RefineNet(nn.Module):
    """How the pose of the rendered object has to change to match the image."""

    def __init__(self):
        super().__init__()
        self.encodeA = _single_encoder()
        self.encodeAB = _pair_encoder()
        self.pos_embed = PositionalEmbedding(WIDTH, 400)
        self.trans_head, self.rot_head = (
            nn.Sequential(nn.TransformerEncoderLayer(WIDTH, 4, WIDTH, batch_first=True), nn.Linear(WIDTH, 3))
            for _ in range(2))

    def forward(self, rendered, seen):
        features = self.pos_embed(_encode_pairs(self.encodeA, self.encodeAB, rendered, seen))
        return self.trans_head(features).mean(dim=1), self.rot_head(features).mean(dim=1)


class ScoreNet(nn.Module):
    """How well each of the poses fits, compared with the others."""

    def __init__(self):
        super().__init__()
        self.encoderA = _single_encoder()
        self.encoderAB = _pair_encoder()
        self.att = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.att_cross = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.pos_embed = PositionalEmbedding(WIDTH, 400)
        self.linear = nn.Linear(WIDTH, 1)

    def features(self, rendered, seen):
        x = self.pos_embed(_encode_pairs(self.encoderA, self.encoderAB, rendered, seen))
        return self.att(x, x, x)[0].mean(dim=1)

    def forward(self, features):
        x = features[None]
        return self.linear(self.att_cross(x, x, x)[0]).reshape(-1)
