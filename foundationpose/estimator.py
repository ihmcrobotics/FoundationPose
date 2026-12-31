# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.
#
# Derived from FoundationPose; see LICENSE. For research and evaluation only.
"""Finds the pose of an object from an image with depth, and follows it.

Poses are 4 x 4 matrices from the mesh frame to the camera frame, in meters
(x right, y down, z forward).
"""
import pathlib

import numpy as np
import torch
import trimesh
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from . import images
from .networks import RefineNet, ScoreNet
from .rendering import MeshOnGpu, render

REFINER_FILE = pathlib.Path("2023-10-28-18-33-37") / "model_best.pth"
SCORER_FILE = pathlib.Path("2024-01-11-20-02-45") / "model_best.pth"

CROP_SIZE = 160
REFINER_MARGIN, SCORER_MARGIN = 1.2, 1.1      # size of the crop, compared with the object
REFINER_NEAREST, SCORER_NEAREST = 0.001, 0.1  # meters
LARGEST_TURN = 0.3490658503988659             # radians in one step of the refiner
PAIRS_AT_ONCE = 64                            # limits the memory


class ObjectModel:
    """A mesh (trimesh, in meters) that is ready for the estimator."""

    def __init__(self, mesh, device):
        low, high = np.asarray(mesh.bounds, dtype=float)
        self.center = (low + high) / 2
        self.diameter = _diameter(np.asarray(mesh.vertices, dtype=float))
        self.mesh = MeshOnGpu(mesh, self.center, device)


def _diameter(points):
    try:
        points = points[ConvexHull(points).vertices]
    except QhullError:  # a flat mesh
        pass
    if len(points) > 5000:
        points = points[np.random.default_rng(0).choice(len(points), 5000, replace=False)]
    return float(pdist(points).max())


def _rotation_grid():
    """Turned views from all around the object, at least 30 degrees apart."""
    backward = trimesh.creation.icosphere(subdivisions=1).vertices
    forward = -backward / np.linalg.norm(backward, axis=1, keepdims=True)
    right = np.cross([0, 0, 1], forward)
    right[(right == 0).all(axis=1)] = [1, 0, 0]
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    cameras = np.stack([right, np.cross(forward, right), forward], axis=-1)
    kept = []
    for camera in cameras:
        for angle in range(0, 360, 60):
            rotation = (camera @ Rotation.from_euler("z", angle, degrees=True).as_matrix()).T
            cosines = [(np.sum(rotation * other) - 1) / 2 for other in kept]
            if not kept or np.degrees(np.arccos(np.clip(max(cosines), -1, 1))) >= 30:
                kept.append(rotation)
    return np.array(kept)


def _rotations(vectors):
    """Rotation matrices of rotation vectors."""
    x, y, z = vectors.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.linalg.matrix_exp(torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(-1, 3, 3))


class PoseEstimator:
    def __init__(self, weights_folder, device="cuda"):
        self.device = torch.device(device)
        weights_folder = pathlib.Path(weights_folder)
        self.refiner = self._load(RefineNet(), weights_folder / REFINER_FILE)
        self.scorer = self._load(ScoreNet(), weights_folder / SCORER_FILE)
        self._rotation_grid = torch.as_tensor(_rotation_grid(), dtype=torch.float32, device=self.device)

    def _load(self, network, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        network.load_state_dict(weights.get("model", weights))
        return network.to(self.device).eval()

    def to(self, device):
        """Move the networks, for example to make room on the GPU."""
        self.device = torch.device(device)
        self.refiner.to(self.device)
        self.scorer.to(self.device)
        self._rotation_grid = self._rotation_grid.to(self.device)

    def prepare_object(self, mesh):
        return ObjectModel(mesh, self.device)

    @torch.inference_mode()
    def estimate(self, model, image, depth, camera, mask, iterations=5):
        """The pose of the object that is marked by `mask`, or None if there is no depth on it.

        `image` is RGB with values up to 255, `depth` is in meters with 0 where nothing was measured.
        """
        frame = self._frame(image, depth, camera)
        mask = torch.as_tensor(np.asarray(mask) > 0, device=self.device)
        on_object = frame["points"][..., 2][mask & (frame["points"][..., 2] >= images.NEAREST)]
        if len(on_object) < 4:
            return None
        rows, columns = mask.nonzero(as_tuple=True)
        x, y = (columns.min() + columns.max()) / 2, (rows.min() + rows.max()) / 2
        K, distance = frame["camera"], on_object.quantile(0.5) if len(on_object) < 10**7 else on_object.median()
        poses = torch.eye(4, device=self.device).repeat(len(self._rotation_grid), 1, 1)
        poses[:, :3, :3] = self._rotation_grid
        poses[:, :3, 3] = torch.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], torch.ones_like(x)]) * distance
        poses = self._refine(model, frame, poses, iterations)
        return self._to_mesh_frame(model, poses[self._scores(model, frame, poses).argmax()])

    @torch.inference_mode()
    def refine(self, model, image, depth, camera, pose, iterations=2):
        """Improve a pose that is nearly right, for example the one of the previous image."""
        frame = self._frame(image, depth, camera)
        start = np.array(pose, dtype=np.float64)
        start[:3, 3] += start[:3, :3] @ model.center
        poses = torch.as_tensor(start, dtype=torch.float32, device=self.device)[None]
        return self._to_mesh_frame(model, self._refine(model, frame, poses, iterations)[0])

    # ---- steps ----
    def _frame(self, image, depth, camera):
        camera = torch.as_tensor(np.asarray(camera), dtype=torch.float32, device=self.device)
        depth = torch.as_tensor(np.asarray(depth), dtype=torch.float32, device=self.device)
        depth = images.smooth_depth(images.erode_depth(depth))
        color = torch.as_tensor(np.array(image), device=self.device).float()[..., :3] / 255
        return {"color": color, "points": images.depth_to_points(depth, camera), "camera": camera}

    @staticmethod
    def _to_mesh_frame(model, pose):
        """The networks work with a mesh that has its center at zero."""
        pose = pose.double().cpu().numpy()
        turn, _scale, back = np.linalg.svd(pose[:3, :3])  # rounding adds up over many steps
        pose[:3, :3] = turn @ back
        pose[:3, 3] -= pose[:3, :3] @ model.center
        return pose

    def _pairs(self, model, frame, poses, margin, nearest):
        """What the object would look like in each pose, and what the image shows there."""
        radius = model.diameter / 2
        windows = images.crop_windows(poses[:, :3, 3], frame["camera"], radius * margin)
        color, points = render(model.mesh, poses, frame["camera"], windows, CROP_SIZE)
        seen_color = images.crop(frame["color"], windows, CROP_SIZE, "bilinear")
        seen_points = images.crop(frame["points"], windows, CROP_SIZE, "nearest")

        def relative(values):
            missing = values[:, 2:] < nearest
            values = (values - poses[:, :3, 3, None, None]) / radius
            return torch.where(missing | (values.abs() >= 2), 0, values)
        return torch.cat([color, relative(points)], 1), torch.cat([seen_color, relative(seen_points)], 1)

    def _refine(self, model, frame, poses, iterations):
        for _ in range(iterations):
            better = []
            for some in poses.split(PAIRS_AT_ONCE):
                pairs = self._pairs(model, frame, some, REFINER_MARGIN, REFINER_NEAREST)
                with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                    shift, turn = self.refiner(*pairs)
                new = some.clone()
                new[:, :3, 3] += shift.float() * model.diameter / 2
                turn = _rotations(torch.tanh(turn.float()) * LARGEST_TURN).transpose(1, 2)
                new[:, :3, :3] = turn @ some[:, :3, :3]
                better.append(new)
            poses = torch.cat(better)
        return poses

    def _scores(self, model, frame, poses):
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            features = [self.scorer.features(*self._pairs(model, frame, some, SCORER_MARGIN, SCORER_NEAREST))
                        for some in poses.split(PAIRS_AT_ONCE)]
            return self.scorer(torch.cat(features)).float()
