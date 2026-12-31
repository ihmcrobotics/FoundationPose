# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#
# Derived from FoundationPose; see LICENSE. For research and evaluation only.
"""Draws one mesh in many poses at once, without a graphics library."""
import numpy as np
import torch
import torch.nn.functional as F

LARGEST_TEXTURE = 2048
POSES_AT_ONCE = 32
FRAGMENTS_AT_ONCE = 4_000_000  # candidate pixels; limits the memory
AMBIENT, DIFFUSE = 0.8, 0.5


class MeshOnGpu:
    def __init__(self, mesh, center, device):
        def tensor(values, dtype=torch.float32):
            return torch.as_tensor(np.array(values), dtype=dtype, device=device)

        self.vertices = tensor(mesh.vertices - center)
        self.normals = tensor(mesh.vertex_normals)
        self.faces = tensor(mesh.faces, torch.int64)
        self.texture = self.uv = None
        self.colors = torch.full_like(self.vertices, 0.5)
        visual = mesh.visual
        kind = getattr(visual, "kind", None)  # None: the file has no colors
        if kind == "texture" and visual.uv is not None and len(visual.uv) == len(mesh.vertices):
            image = getattr(visual.material, "image", None) or getattr(visual.material, "baseColorTexture", None)
            if image is not None:
                image = image.convert("RGB")
                image.thumbnail((LARGEST_TEXTURE, LARGEST_TEXTURE))
                self.texture = tensor(image).permute(2, 0, 1)[None] / 255
                self.uv = tensor(visual.uv)
        elif kind in ("vertex", "face"):
            self.colors = tensor(visual.vertex_colors)[:, :3] / 255


def _candidates(corners, size):
    """The pixels in the box around every triangle: (triangle, x, y)."""
    low = corners.amin(dim=1).ceil().clamp(min=0)
    high = corners.amax(dim=1).floor().clamp(max=size - 1)
    shape = (high - low + 1).clamp(min=0).long()
    counts = shape[:, 0] * shape[:, 1]
    start, end = 0, 0
    ends = counts.cumsum(0)
    while start < len(counts):
        before = ends[start - 1] if start else 0
        end = max(int(torch.searchsorted(ends, before + FRAGMENTS_AT_ONCE, right=True)), start + 1)
        triangle = torch.repeat_interleave(torch.arange(start, end, device=corners.device), counts[start:end])
        if len(triangle):
            place = torch.arange(len(triangle), device=corners.device) - (ends[triangle] - counts[triangle] - before)
            columns = shape[triangle, 0]
            yield triangle, low[triangle, 0].long() + place % columns, low[triangle, 1].long() + place // columns
        start = end


def _rasterize(corners, inverse_depth, pose_of, poses, size):
    """For each pixel the closest triangle (-1: none) and the weights of its corners."""
    device = corners.device
    best = torch.zeros(poses * size * size, device=device)  # inverse depth, so larger is closer
    owner = torch.full((poses * size * size,), -1, dtype=torch.int64, device=device)
    weights = torch.zeros(poses * size * size, 3, device=device)
    a, b, c = corners.unbind(1)
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    for triangle, x, y in _candidates(corners, size):
        pixel = torch.stack([x, y], -1).float()

        def side(p, q):
            return (q[triangle, 0] - p[triangle, 0]) * (pixel[:, 1] - p[triangle, 1]) - (
                q[triangle, 1] - p[triangle, 1]) * (pixel[:, 0] - p[triangle, 0])

        flat = torch.stack([side(b, c), side(c, a), side(a, b)], -1) / area[triangle, None]
        hit = (flat >= 0).all(-1) & area[triangle].ne(0)
        triangle, x, y, flat = triangle[hit], x[hit], y[hit], flat[hit]
        shares = flat * inverse_depth[triangle]
        closeness = shares.sum(-1)
        place = (pose_of[triangle] * size + y) * size + x
        best.scatter_reduce_(0, place, closeness, "amax")
        front = closeness >= best[place]
        place = place[front]
        owner[place] = triangle[front]
        # of two triangles at the same depth, take the weights of the one that was kept
        kept = owner[place] == triangle[front]
        weights[place[kept]] = (shares[front] / closeness[front, None])[kept]
    return owner, weights


def render(mesh, poses, camera, windows, size):
    """(colors, points in the camera frame), each batch x 3 x size x size, 0 next to the object."""
    parts = [_render(mesh, poses[i:i + POSES_AT_ONCE], camera, windows[i:i + POSES_AT_ONCE], size)
             for i in range(0, len(poses), POSES_AT_ONCE)]
    return tuple(torch.cat(images) for images in zip(*parts))


def _render(mesh, poses, camera, windows, size):
    count = len(poses)
    points = mesh.vertices @ poses[:, :3, :3].transpose(1, 2) + poses[:, None, :3, 3]
    depth = points[..., 2]
    pixels = (points @ camera.T)[..., :2] / depth[..., None]
    # the renderer that the networks were trained with covered the first to the last pixel of the crop
    start, end = windows[:, None, :2], windows[:, None, :2] + (windows[:, None, 2:] - windows[:, None, :2]) * (size - 1) / size
    pixels = (pixels - start) / (end - start) * size - 0.5

    corner_depth = depth[:, mesh.faces]
    usable = (corner_depth > 0.001).all(-1)
    pose_of, face_of = usable.nonzero(as_tuple=True)
    faces = mesh.faces[face_of]
    owner, weights = _rasterize(pixels[pose_of[:, None], faces], 1 / corner_depth[pose_of, face_of], pose_of, count, size)

    covered = (owner >= 0).nonzero()[:, 0]
    owner, weights = owner[covered], weights[covered][..., None]
    corners, pose = faces[owner], pose_of[owner]
    place = (weights * points[pose[:, None], corners]).sum(1)

    normals = F.normalize(mesh.normals @ poses[:, :3, :3].transpose(1, 2), dim=-1)
    light = (weights * (-normals[pose[:, None], corners][..., 2:]).clamp(0, 1)).sum(1)  # from the camera
    if mesh.texture is not None:
        uv = (weights * mesh.uv[corners]).sum(1) % 1.0
        grid = torch.stack([uv[:, 0], 1 - uv[:, 1]], -1) * 2 - 1
        color = F.grid_sample(mesh.texture, grid[None, None], mode="bilinear", padding_mode="border",
                              align_corners=False)[0, :, 0].T
    else:
        color = (weights * mesh.colors[corners]).sum(1)
    color = (color * (AMBIENT + DIFFUSE * light)).clamp(0, 1)

    images = []
    for values in (color, place):
        image = torch.zeros(count * size * size, 3, device=points.device)
        image[covered] = values
        images.append(image.reshape(count, size, size, 3).permute(0, 3, 1, 2))
    return images
