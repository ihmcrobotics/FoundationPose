# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#
# Derived from FoundationPose; see LICENSE. For research and evaluation only.
"""Depth filters and crops."""
import torch
import torch.nn.functional as F

NEAREST = 0.001  # meters; closer means there is no measurement


def _neighbors(depth, radius):
    """(neighbor, whether it is in the image, squared distance in pixels) for the square around every pixel."""
    height, width = depth.shape
    padded = F.pad(depth[None, None], [radius] * 4)[0, 0]
    inside = F.pad(torch.ones_like(depth)[None, None], [radius] * 4)[0, 0] > 0
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            window = slice(dy, dy + height), slice(dx, dx + width)
            yield padded[window], inside[window], (dy - radius) ** 2 + (dx - radius) ** 2


def erode_depth(depth, radius=2, difference=0.001, ratio=0.8):
    """Remove pixels that differ from most of their neighbors."""
    bad, total = torch.zeros_like(depth), torch.zeros_like(depth)
    for near, inside, _distance in _neighbors(depth, radius):
        total += inside
        bad += inside & ((near < NEAREST) | ((near - depth).abs() > difference))
    return torch.where((bad / total > ratio) | (depth < NEAREST), 0, depth)


def smooth_depth(depth, radius=2, sigma=2.0, difference=0.01):
    """Average over the neighbors at about the same depth."""
    count, total = torch.zeros_like(depth), torch.zeros_like(depth)
    for near, _inside, _distance in _neighbors(depth, radius):
        valid = near >= NEAREST
        count += valid
        total += near * valid
    mean = total / count.clamp(min=1)
    weights, total = torch.zeros_like(depth), torch.zeros_like(depth)
    for near, _inside, distance in _neighbors(depth, radius):
        weight = ((near >= NEAREST) & ((near - mean).abs() < difference)) * torch.exp(
            torch.tensor(-distance / (2 * sigma ** 2), device=depth.device))
        weights += weight
        total += near * weight
    return torch.where(weights > 0, total / weights.clamp(min=1e-9), 0)


def depth_to_points(depth, camera):
    """height x width x 3 points in the camera frame, 0 where there is no measurement"""
    height, width = depth.shape
    y, x = torch.meshgrid(torch.arange(height, device=depth.device), torch.arange(width, device=depth.device), indexing="ij")
    points = torch.stack([(x - camera[0, 2]) * depth / camera[0, 0], (y - camera[1, 2]) * depth / camera[1, 1], depth], -1)
    return torch.where(depth[..., None] < NEAREST, 0, points)


def crop_windows(positions, camera, radius):
    """batch x 4: left, top, right, bottom of the square around the object at each position."""
    offsets = torch.eye(3, device=positions.device) * radius
    corners = positions[:, None] + torch.cat([torch.zeros_like(offsets[:1]), offsets, -offsets])
    pixels = corners @ camera.T
    pixels = pixels[..., :2] / pixels[..., 2:]
    center = pixels[:, 0]
    half = (pixels - center[:, None]).abs().amax(dim=(1, 2))[:, None]
    return torch.cat([center - half, center + half], dim=1).round()


def crop(image, windows, size, mode):
    """batch x channels x size x size crops of an image with the shape height x width x channels.

    The networks were trained on crops with these exact, slightly shifted, sampling positions.
    """
    height, width, channels = image.shape
    steps = torch.arange(size, device=image.device) / size
    x = windows[:, 0:1] + steps * (windows[:, 2:3] - windows[:, 0:1])
    y = windows[:, 1:2] + steps * (windows[:, 3:4] - windows[:, 1:2])
    x, y = 2 * x / (width - 1) - 1, 2 * y / (height - 1) - 1
    grid = torch.stack([x[:, None].expand(-1, size, -1), y[:, :, None].expand(-1, -1, size)], dim=-1)
    crops = F.grid_sample(image.permute(2, 0, 1)[None], grid.reshape(1, -1, size, 2), mode=mode, align_corners=False)
    return crops.reshape(channels, -1, size, size).permute(1, 0, 2, 3)
