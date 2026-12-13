"""Minecraft camera model: pinhole, vertical FOV, no roll."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    position: np.ndarray  # eye, world coordinates
    yaw: float            # degrees, F3 convention
    pitch: float          # degrees, positive looks down
    fov: float            # degrees, vertical
    width: int
    height: int

    @classmethod
    def from_params(cls, params, width, height):
        """params = (pitch, yaw, fov, eye height above the plane y=0, x, z)."""
        pitch, yaw, fov, altitude, x, z = params
        return cls(np.array([x, altitude, z]), yaw, pitch, fov, width, height)

    @property
    def focal(self):
        return (self.height / 2) / np.tan(np.radians(self.fov) / 2)

    def basis(self):
        """(right, up, forward) unit vectors."""
        yaw, pitch = np.radians(self.yaw), np.radians(self.pitch)
        forward = np.array([-np.sin(yaw) * np.cos(pitch), -np.sin(pitch),
                            np.cos(yaw) * np.cos(pitch)])
        right = np.array([-np.cos(yaw), 0.0, -np.sin(yaw)])
        # right x forward, written out because this is called thousands of times
        up = np.array([-np.sin(yaw) * np.sin(pitch), np.cos(pitch), np.cos(yaw) * np.sin(pitch)])
        return right, up, forward

    def project(self, points):
        """World points (..., 3) -> pixels (..., 2) and depth. Pixel 0 has its centre at 0.0."""
        right, up, forward = self.basis()
        delta = points - self.position
        depth = delta @ forward
        safe = np.where(depth > 1e-6, depth, np.nan)
        u = self.width / 2 + self.focal * (delta @ right) / safe - 0.5
        v = self.height / 2 - self.focal * (delta @ up) / safe - 0.5
        return np.stack([u, v], axis=-1), depth
