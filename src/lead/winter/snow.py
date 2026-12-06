"""Image-space snow model v4 for closed-loop camera perturbation.

v4 keeps the v3 interface (``SnowRenderer``, ``CameraGeometry``, ``EgoPose``,
``PRESETS``, ``levels_from_env``, ``_COVER_LUT``) and adds an optional CARLA
depth image to ``SnowRenderer.__call__``. v3 was physically plausible but too
weak: heavy ground cover left lane markings visible, nothing but the ground got
snow, cover was almost invisible at night and heavy snowfall looked like faint
dots. v4 changes:

    * Depth-based surface normals. With a depth image every pixel is lifted to
      3D, normals are estimated from depth gradients, and every surface that
      faces upward gets snow: car roofs and bonnets, ledges, vegetation, road
      furniture. Without depth the renderer falls back to ground classes only.
    * Cover levels that cover. Road coverage grows from snow along the kerbs and
      patches (light) to a covered road with slush tracks (medium) to a white road
      with buried markings and packed tracks (heavy). Sidewalks and terrain reach
      full cover at heavy.
    * Night visibility. Snow receives an urban sky-glow floor at night, so it is
      light grey against black asphalt instead of vanishing.
    * Strong snowfall. Many more and larger flakes (aggregates up to about 2 cm),
      soft out-of-focus flakes close to the lens, forward-scatter softening and
      snow and water on the lens. Visibility: light 1000 m, medium 400 m, heavy
      150 m (AIM 7-1-17 classes: light > 805 m, moderate 402-805 m, heavy <= 402 m;
      medium sits at the moderate/heavy boundary).
    * True-depth extinction when depth is available.

Lighting stays as in v3: composition in linear light, snow radiance =
irradiance x albedo, airlight estimated from the scene, halos around lights at
night, flakes lit by airlight, halos and ego headlights.

The semantic image, the depth image and the ego pose are privileged simulator
information. They are used only to render the perturbation and are never passed
to the policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

VERSION = "4.5"

# CARLA 0.9.14+ semantic tags (CityScapes-based palette).
TAG_ROAD = 1
TAG_SIDEWALK = 2
TAG_VEGETATION = 9
TAG_TERRAIN = 10
TAG_SKY = 11
TAG_PEDESTRIAN = 12
TAG_RIDER = 13
TAG_WATER = 23
TAG_ROADLINE = 24
TAG_GROUND = 25

_COVER_LUT = np.zeros(256, dtype=np.float32)  # ground classes (also used for mask dumps)
for _t in (TAG_ROAD, TAG_ROADLINE):
    _COVER_LUT[_t] = 0.80
for _t in (TAG_SIDEWALK, TAG_TERRAIN, TAG_GROUND):
    _COVER_LUT[_t] = 1.00
_ROAD_LUT = np.zeros(256, dtype=np.float32)
_ROAD_LUT[TAG_ROAD] = 1.0
_ROAD_LUT[TAG_ROADLINE] = 1.0
_GROUND_LUT = (_COVER_LUT > 0).astype(np.float32)
_SIDE_LUT = _GROUND_LUT - _ROAD_LUT
# Non-ground surfaces that can hold snow on their upward-facing parts.
_UPSNOW_LUT = np.ones(256, dtype=np.float32)
for _t in (0, TAG_SKY, TAG_PEDESTRIAN, TAG_RIDER, TAG_WATER):
    _UPSNOW_LUT[_t] = 0.0
_UPSNOW_LUT[_GROUND_LUT > 0] = 0.0

# Approximate diffuse albedo of the clear surface (to turn brightness into irradiance).
_ALBEDO_LUT = np.full(256, 0.20, dtype=np.float32)
_ALBEDO_LUT[TAG_ROAD] = 0.12
_ALBEDO_LUT[TAG_ROADLINE] = 0.65
_ALBEDO_LUT[TAG_SIDEWALK] = 0.25
_ALBEDO_LUT[TAG_TERRAIN] = 0.18
_ALBEDO_LUT[TAG_GROUND] = 0.20

SNOW_ALBEDO_FRESH = 0.90
NIGHT_SKYGLOW = 0.06  # linear irradiance floor for snow at night (urban sky glow)

PRESETS: dict[str, tuple[float, float]] = {
    "off": (0.0, 0.0),
    "light": (0.3, 0.3),
    "medium": (0.6, 0.6),
    "heavy": (0.9, 0.9),
    "fall_only": (0.6, 0.0),
    "cover_only": (0.0, 0.6),
    "fall_light": (0.3, 0.0), "fall_medium": (0.6, 0.0), "fall_heavy": (0.9, 0.0),
    "cover_light": (0.0, 0.3), "cover_medium": (0.0, 0.6), "cover_heavy": (0.0, 0.9),
}

_BGR_TO_Y = np.array([0.114, 0.587, 0.299], dtype=np.float32)
_GAMMA = 2.2
_TO_LIN = ((np.arange(256, dtype=np.float32) / 255.0) ** _GAMMA).astype(np.float32)
_TO_SRGB = (np.clip((np.arange(4096, dtype=np.float32) / 4095.0) ** (1.0 / _GAMMA), 0, 1) * 255.0 + 0.5).astype(np.uint8)


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _to_srgb(lin: np.ndarray) -> np.ndarray:
    return _TO_SRGB[np.clip(lin * 4095.0 + 0.5, 0, 4095).astype(np.int32)]


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), max(float(sigma), 0.3))


def _blur_lr(img: np.ndarray, sigma_x: float, sigma_y: float | None = None) -> np.ndarray:
    """Gaussian blur computed at half resolution; adequate for sigma >= 3 px."""
    sigma_y = sigma_x if sigma_y is None else sigma_y
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=max(sigma_x / 2.0, 0.3), sigmaY=max(sigma_y / 2.0, 0.3))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def night_factor(airlight: np.ndarray) -> float:
    """1 at night, 0 in daylight, from the airlight luminance."""
    y = float(airlight @ _BGR_TO_Y)
    return float(np.clip((0.15 - y) / (0.15 - 0.02), 0.0, 1.0))


def visibility_m(fall: float) -> float:
    """Meteorological optical range: light 1000 m, medium 400 m, heavy 160 m."""
    return 1000.0 * 0.4 ** ((_clip01(fall) - 0.3) / 0.3)


@dataclass(frozen=True)
class EgoPose:
    """Ego pose in the CARLA world frame (metres, degrees)."""

    x: float
    y: float
    yaw_deg: float


class CameraGeometry:
    """Pinhole camera with ground-plane projection and per-pixel rays.

    CARLA convention: x forward, y right, z up; rotation (roll, pitch, yaw) in
    degrees. The ground is assumed flat at z = 0 in the ego frame.
    """

    def __init__(self, width: int, height: int, fov_deg: float, pos: tuple, rot: tuple,
                 max_range_m: float = 120.0) -> None:
        self.width, self.height = int(width), int(height)
        self.f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.pos = tuple(float(p) for p in pos)
        self.rot = tuple(float(r) for r in rot)
        uu, vv = np.meshgrid(np.arange(width, dtype=np.float32) + 0.5,
                             np.arange(height, dtype=np.float32) + 0.5)
        self.ray_y = ((uu - width / 2.0) / self.f).astype(np.float32)
        self.ray_z = (-(vv - height / 2.0) / self.f).astype(np.float32)
        self.ray_norm = np.sqrt(1.0 + self.ray_y ** 2 + self.ray_z ** 2).astype(np.float32)
        pitch, yaw = math.radians(rot[1]), math.radians(rot[2])
        rx = np.ones_like(uu)
        x1 = rx * math.cos(pitch) - self.ray_z * math.sin(pitch)
        z1 = rx * math.sin(pitch) + self.ray_z * math.cos(pitch)
        x2 = x1 * math.cos(yaw) - self.ray_y * math.sin(yaw)
        y2 = x1 * math.sin(yaw) + self.ray_y * math.cos(yaw)
        height_m = float(pos[2])
        valid = z1 < -1e-3
        t = np.where(valid, height_m / np.maximum(-z1, 1e-3), 0.0)
        self.gx = (pos[0] + t * x2).astype(np.float32)
        self.gy = (pos[1] + t * y2).astype(np.float32)
        self.dist = np.hypot(self.gx, self.gy).astype(np.float32)
        self.ray_len = (t * np.sqrt(x2 ** 2 + y2 ** 2 + z1 ** 2)).astype(np.float32)
        self.valid = valid & (self.dist < max_range_m)
        # World up direction expressed in the camera frame (roll ignored).
        self.up_cam = np.array([math.sin(pitch), 0.0, math.cos(pitch)], dtype=np.float32)

    def world(self, pose: EgoPose) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(math.radians(pose.yaw_deg)), math.sin(math.radians(pose.yaw_deg))
        return pose.x + c * self.gx - s * self.gy, pose.y + s * self.gx + c * self.gy


_NOISE_CACHE: dict[tuple[int, int, float], np.ndarray] = {}


def periodic_noise(size: int, seed: int, beta: float = 2.2) -> np.ndarray:
    """Seamlessly tiling 1/f^beta noise, z-scored. Shared by all cameras of a seed."""
    key = (size, seed, beta)
    if key not in _NOISE_CACHE:
        rng = np.random.default_rng(seed)
        spectrum = np.fft.fft2(rng.standard_normal((size, size)))
        k = np.hypot(*np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size)))
        k[0, 0] = 1.0
        spectrum *= k ** (-beta / 2.0)
        spectrum[0, 0] = 0.0
        field = np.real(np.fft.ifft2(spectrum)).astype(np.float32)
        _NOISE_CACHE[key] = (field - field.mean()) / max(float(field.std()), 1e-6)
    return _NOISE_CACHE[key]


def _quantile_of(noise: np.ndarray, frac: float) -> float:
    """Threshold above which a fraction `frac` of the noise values lies."""
    return float(np.quantile(noise[::4, ::4], 1.0 - float(np.clip(frac, 0.001, 0.999))))


class SnowRenderer:
    """Stateful snow renderer. One instance per camera per episode."""

    def __init__(
        self,
        height: int,
        width: int,
        fall: float,
        cover: float,
        world_seed: int = 0,
        particle_seed: int = 0,
        fps: float = 20.0,
        geometry: CameraGeometry | None = None,
        noise_size: int = 1024,
        noise_res_m: float = 0.10,
        tracks: float = 1.0,
        wind: float = 0.15,
        fov_deg: float = 60.0,
        lens: bool = True,
    ) -> None:
        self.h, self.w = int(height), int(width)
        self.fall = _clip01(fall)
        self.cover = _clip01(cover)
        self.dt = 1.0 / float(fps)
        self.geometry = geometry
        self.scale = self.h / 384.0
        self.noise_size = noise_size
        self.noise_res_m = noise_res_m
        self.coarse = periodic_noise(noise_size, world_seed, beta=2.8)
        fine = periodic_noise(noise_size, world_seed + 1, beta=1.2)
        idx = (np.arange(noise_size) * 4) % noise_size
        self._noise2 = np.ascontiguousarray(np.dstack([self.coarse, fine[np.ix_(idx, idx)]]).astype(np.float32))
        self.tracks = _clip01(tracks)
        self.wind_ms = 3.0 * wind
        self.beta = 3.0 / visibility_m(self.fall) if self.fall > 0 else 0.0
        self.f_px = geometry.f if geometry is not None else self.w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.cam_yaw = math.radians(geometry.rot[2]) if geometry is not None else 0.0
        self.cam_z = geometry.pos[2] if geometry is not None else 2.25
        self.rng = np.random.default_rng(particle_seed)
        self._prev_pose: EgoPose | None = None
        self._airlight: np.ndarray | None = None
        self._kappa = 0.0
        self._rows = np.arange(self.h, dtype=np.int32)[:, None]

        c = self.cover
        # Coverage fractions per surface type, growing with the cover level.
        self.frac_road = float(np.clip((c - 0.1) / 0.75, 0.0, 1.0) ** 0.8)
        self.frac_side = float(np.clip(0.35 + 0.70 * c, 0.0, 1.0))
        self.frac_up = float(np.clip(0.20 + 0.85 * c, 0.0, 1.0))
        self._thr_road = _quantile_of(self.coarse, self.frac_road)
        self._thr_side = _quantile_of(self.coarse, self.frac_side)
        self._thr_up = _quantile_of(self.coarse, self.frac_up)

        if geometry is not None:
            self._track_fade = (np.clip(1.0 - (geometry.dist - 25.0) / 25.0, 0.0, 1.0) * geometry.valid).astype(np.float32)
            self._gx2 = (geometry.gx ** 2 / 2.0).astype(np.float32)
        else:
            self._track_fade = None

        # 3D particles in the camera frame (x forward, y right, z up), metres.
        self.x_near, self.x_far = 0.35, 20.0
        area = (self.h * self.w) / (384 * 384)
        self.n_particles = int(round(7000 * self.fall * area)) if self.fall > 0 else 0
        self.tan_half = (self.w / 2.0) / self.f_px * 1.15
        if self.n_particles:
            self.p = self._spawn(self.n_particles, uniform=True)
            median = 0.005 + 0.012 * self.fall
            self.diam = np.clip(self.rng.lognormal(math.log(median), 0.5, self.n_particles), 0.002, 0.04)
            self.phase = self.rng.uniform(0, 2 * np.pi, self.n_particles)

        # Snow and water on the lens: soft blobs that appear and melt away.
        self.lens = bool(lens) and self.fall > 0
        self._lens_blobs: list[list[float]] = []  # x, y, radius, age, life

    # ------------------------------------------------------------------
    def _spawn(self, n: int, uniform: bool) -> np.ndarray:
        u = self.rng.uniform(0.0, 1.0, n)
        x = self.x_near + (self.x_far - self.x_near) * u ** 1.5
        top = np.zeros(n, bool) if uniform else self.rng.uniform(0.0, 1.0, n) < 0.5
        if not uniform:
            x = np.where(top, x, self.rng.uniform(0.85 * self.x_far, self.x_far, n))
        # Sample height uniformly in the visible air column above the ground. Clamping a
        # symmetric sample to the ground instead piles flakes up in a band at the horizon.
        z_lo = np.maximum(-x * self.tan_half, -self.cam_z + 0.05)
        z_hi = x * self.tan_half
        z = np.where(top, self.rng.uniform(1.05, 1.35, n) * z_hi, z_lo + (z_hi - z_lo) * self.rng.uniform(0.0, 1.0, n))
        y = self.rng.uniform(-1.0, 1.0, n) * x * self.tan_half
        return np.stack([x, y, z], axis=1).astype(np.float32)

    def _ego_motion(self, pose: EgoPose | None) -> tuple[np.ndarray, float]:
        if pose is None or self._prev_pose is None:
            self._prev_pose = pose
            return np.zeros(3, dtype=np.float32), 0.0
        dx, dy = pose.x - self._prev_pose.x, pose.y - self._prev_pose.y
        dyaw = math.radians((pose.yaw_deg - self._prev_pose.yaw_deg + 180.0) % 360.0 - 180.0)
        self._prev_pose = pose
        yaw = math.radians(pose.yaw_deg)
        vx_ego = (math.cos(yaw) * dx + math.sin(yaw) * dy) / self.dt
        vy_ego = (-math.sin(yaw) * dx + math.cos(yaw) * dy) / self.dt
        ds = vx_ego * self.dt
        if abs(ds) > 0.05:
            self._kappa = 0.8 * self._kappa + 0.2 * float(np.clip(dyaw / ds, -0.15, 0.15))
        c, s = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
        v_cam = np.array([c * vx_ego + s * vy_ego, -s * vx_ego + c * vy_ego, 0.0], dtype=np.float32)
        if np.hypot(v_cam[0], v_cam[1]) > 60.0:
            return np.zeros(3, dtype=np.float32), 0.0
        return v_cam, dyaw

    # ------------------------------------------------------------------
    def _range(self, semantic: np.ndarray | None, depth: np.ndarray | None) -> np.ndarray:
        """Distance along the ray in metres; inf for sky."""
        g = self.geometry
        if depth is not None and g is not None:
            r = depth.astype(np.float32) * g.ray_norm
            sky = (depth >= 900.0)
            if semantic is not None:
                sky |= semantic == TAG_SKY
            return np.where(sky, np.inf, r).astype(np.float32)
        if g is None:
            rows = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None]
            d = np.where(rows > 0.5, 2.25 / np.maximum(rows - 0.5, 1e-3) * 0.5, 1e4)
            return np.broadcast_to(d, (self.h, self.w)).astype(np.float32)
        if semantic is None:
            return np.where(g.valid, g.ray_len, 300.0).astype(np.float32)
        ground = (_GROUND_LUT[semantic] > 0) & g.valid
        flipped = ground[::-1]
        idx = np.maximum.accumulate(np.where(flipped, self._rows, 0), axis=0)
        seen = np.maximum.accumulate(flipped, axis=0)
        d = np.take_along_axis(g.ray_len[::-1], idx, axis=0)
        d = np.where(seen, d, 300.0)[::-1]
        logd = _blur_lr(np.log(np.maximum(d, 0.5)).astype(np.float32), 12.0 * self.scale, 3.0 * self.scale)
        d = np.where(ground, g.ray_len, np.exp(logd))
        return np.where(semantic == TAG_SKY, np.inf, d).astype(np.float32)

    def _upness(self, depth: np.ndarray | None) -> np.ndarray | None:
        """Cosine between the surface normal (from depth) and world up, 0 at depth edges."""
        g = self.geometry
        if depth is None or g is None:
            return None
        h2, w2 = self.h // 2, self.w // 2
        d = cv2.resize(depth.astype(np.float32), (w2, h2), interpolation=cv2.INTER_NEAREST)
        d = cv2.medianBlur(np.minimum(d, 999.0).astype(np.float32), 3)
        ry = cv2.resize(g.ray_y, (w2, h2), interpolation=cv2.INTER_AREA)
        rz = cv2.resize(g.ray_z, (w2, h2), interpolation=cv2.INTER_AREA)
        P = np.stack([d, d * ry, d * rz], axis=-1)
        du = np.zeros_like(P)
        dv = np.zeros_like(P)
        du[:, 1:-1] = (P[:, 2:] - P[:, :-2]) * 0.5
        dv[1:-1] = (P[2:] - P[:-2]) * 0.5
        n = np.cross(du, dv)
        norm = np.linalg.norm(n, axis=-1, keepdims=True)
        n = n / np.maximum(norm, 1e-6)
        # Orient normals towards the camera.
        flip = (n * P).sum(axis=-1) > 0
        n[flip] *= -1.0
        up = n @ g.up_cam
        # Unreliable at depth discontinuities and far away.
        gd = np.hypot(np.abs(du[..., 0]), np.abs(dv[..., 0])) / np.maximum(d, 0.1)
        valid = (gd < 0.08) & (d < 150.0)
        up = np.where(valid, up, 0.0).astype(np.float32)
        # Depth edges are one or two pixels wide; filling them from the neighbours avoids dark
        # outlines between two snow-covered surfaces (e.g. a car roof against the road).
        up = np.where(valid, up, cv2.dilate(up, np.ones((3, 3), np.uint8))).astype(np.float32)
        return cv2.resize(up, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

    def _estimate_airlight(self, lin: np.ndarray, semantic: np.ndarray | None) -> np.ndarray:
        if semantic is not None and np.count_nonzero(semantic == TAG_SKY) > 0.02 * semantic.size:
            px = lin[::2, ::2][semantic[::2, ::2] == TAG_SKY]
        else:
            px = lin[: self.h // 4: 2, ::2].reshape(-1, 3)
        mean = px.mean(axis=0)
        lum = float(np.percentile(px @ _BGR_TO_Y, 60))
        neutral = np.array([1.03, 1.0, 0.96], dtype=np.float32)
        colour = mean / max(float(mean @ _BGR_TO_Y), 1e-6)
        a = np.clip(lum, 0.004, 0.85) * (0.25 * colour + 0.75 * neutral)
        self._airlight = a.astype(np.float32) if self._airlight is None else (0.9 * self._airlight + 0.1 * a).astype(np.float32)
        return self._airlight

    def _cover_fields(self, pose: EgoPose | None, r0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World-anchored coarse noise, fine grain and detail fade for rows r0 and below."""
        g = self.geometry
        rows = self.h - r0
        if g is None or pose is None:
            z = np.zeros((rows, self.w), np.float32)
            return z, z, np.ones((rows, self.w), np.float32)
        c, s_ = math.cos(math.radians(pose.yaw_deg)), math.sin(math.radians(pose.yaw_deg))
        gx, gy = g.gx[r0:], g.gy[r0:]
        mx = np.mod((pose.x + c * gx - s_ * gy) / self.noise_res_m, self.noise_size).astype(np.float32)
        my = np.mod((pose.y + s_ * gx + c * gy) / self.noise_res_m, self.noise_size).astype(np.float32)
        both = cv2.remap(self._noise2, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        detail = np.clip(1.0 - (g.dist[r0:] - 25.0) / 45.0, 0.0, 1.0) * g.valid[r0:]
        return both[..., 0], both[..., 1], detail.astype(np.float32)

    def _tracks(self, coverage_like: np.ndarray, grain: np.ndarray, r0: int) -> np.ndarray:
        g = self.geometry
        if g is None or self._track_fade is None:
            return np.zeros_like(coverage_like)
        lateral_c = g.gy[r0:] - self._kappa * self._gx2[r0:]
        lateral = np.minimum(np.abs(lateral_c - 0.8), np.abs(lateral_c + 0.8))
        width = 0.28 + 0.12 * coverage_like
        tr = np.exp(-(lateral / width) ** 2) * self._track_fade[r0:]
        return (tr * np.clip(0.75 + 0.25 * grain, 0.0, 1.0)).astype(np.float32)

    # ------------------------------------------------------------------
    def _irradiance(self, lin: np.ndarray, semantic: np.ndarray, airlight: np.ndarray) -> np.ndarray:
        """Irradiance map: from ground pixels of known albedo, spread to the whole image."""
        ground = _GROUND_LUT[semantic]
        # Road markings are excluded from the estimate: their apparent albedo varies far more
        # than any fixed value (crosswalks measured about 50x brighter than asphalt at night),
        # so they would imprint through the snow. Their irradiance is filled from the neighbours.
        # The mask is dilated: RGB and semantic edges are not perfectly aligned (anti-aliasing),
        # so bright marking edges tagged as asphalt would otherwise draw outlines.
        k = 2 * max(1, int(round(2 * self.scale))) + 1
        line = cv2.dilate((semantic == TAG_ROADLINE).astype(np.uint8), np.ones((k, k), np.uint8))
        est = ground * (1.0 - line.astype(np.float32))
        y = lin @ _BGR_TO_Y
        sig = 4.0 * self.scale
        w_local = _blur(est, sig)
        e_local = _blur(y * est, sig) / np.maximum(_blur(_ALBEDO_LUT[semantic] * est, sig), 1e-3)
        e_local = np.where(w_local > 1e-3, e_local, 0.0)
        num = _blur_lr(e_local * w_local, 30.0 * self.scale)
        den = _blur_lr(w_local, 30.0 * self.scale)
        e_wide = num / np.maximum(den, 0.02)
        trust = _smoothstep(w_local, 0.05, 0.35)
        e_ground = trust * e_local + (1.0 - trust) * e_wide
        e = np.where(ground > 0, e_ground, np.maximum(e_wide, y / 0.5))
        floor = max(1.2 * float(airlight @ _BGR_TO_Y), NIGHT_SKYGLOW * night_factor(airlight))
        return np.clip(np.maximum(e, floor), 0.0, 1.05).astype(np.float32)

    def _ambient(self, lin: np.ndarray, semantic: np.ndarray | None, airlight: np.ndarray) -> np.ndarray:
        """Wide irradiance map used to light the falling flakes (sky plus light reflected from below)."""
        if semantic is not None and (_GROUND_LUT[semantic] > 0).any():
            e = self._irradiance(lin, semantic, airlight)
        else:
            y = lin @ _BGR_TO_Y
            floor = max(1.2 * float(airlight @ _BGR_TO_Y), NIGHT_SKYGLOW * night_factor(airlight))
            e = np.clip(np.maximum(y / 0.3, floor), 0.0, 1.05)
        return _blur_lr(e.astype(np.float32), 24.0 * self.scale)

    def _cover(self, lin: np.ndarray, semantic: np.ndarray | None, pose: EgoPose | None,
               depth: np.ndarray | None, airlight: np.ndarray) -> np.ndarray:
        c = self.cover
        if c <= 0.0 or semantic is None:
            return lin
        has_ground = np.flatnonzero((_GROUND_LUT[semantic] > 0).any(axis=1))
        r0 = max(0, int(has_ground[0]) - 8) if has_ground.size else self.h
        irr = self._irradiance(lin, semantic, airlight)
        alpha = np.zeros((self.h, self.w), np.float32)
        albedo = np.full((self.h, self.w), SNOW_ALBEDO_FRESH, np.float32)

        if r0 < self.h:
            sem = semantic[r0:]
            road, side = _ROAD_LUT[sem], _SIDE_LUT[sem]
            coarse, grain, detail = self._cover_fields(pose, r0)
            n = coarse * detail
            # Snow collects along the road edges first (kerbs, ploughed banks).
            not_road = _blur_lr(1.0 - road, 10.0 * self.scale)
            edge = np.clip(not_road * 2.5, 0.0, 1.0) * road
            cov_road = _smoothstep(n + 1.6 * edge * (1.0 - self.frac_road), self._thr_road - 0.35, self._thr_road + 0.35)
            if self.frac_road > 0.97:
                cov_road = np.maximum(cov_road, 0.97)
            cov_side = _smoothstep(n, self._thr_side - 0.35, self._thr_side + 0.35)
            track = self._tracks(cov_road, grain, r0) * road * self.tracks
            # Tracks: wet asphalt when cover is thin, packed snow when it is deep.
            track_open = (1.0 - c) ** 1.5
            a_road = cov_road * (0.80 + 0.20 * min(1.0, c / 0.8)) * (1.0 - 0.85 * track * track_open)
            a_side = cov_side * (0.85 + 0.15 * c)
            alpha[r0:] = road * a_road + side * a_side
            alb_road = 0.55 + 0.33 * c  # wet, thin snow -> fresh, deep snow
            alb_track = 0.28 + 0.40 * c  # slush -> packed snow
            alb = road * (alb_road * (1.0 - track) + alb_track * track) + side * SNOW_ALBEDO_FRESH
            # Surface texture of the snow (drifts, footprints, dirt), stronger on deep cover.
            albedo[r0:] = np.where(road + side > 0, alb, SNOW_ALBEDO_FRESH) * (1.0 + (0.08 + 0.06 * c) * grain - 0.04 * c * np.clip(coarse, -2, 2))

        # Upward-facing non-ground surfaces (needs depth).
        up = self._upness(depth)
        if up is not None:
            holder = _UPSNOW_LUT[semantic]
            veg = (semantic == TAG_VEGETATION).astype(np.float32)
            up_thr = 0.55 - 0.25 * veg
            # Screen-space noise is enough for small surfaces; it is seeded and static.
            if not hasattr(self, "_up_noise"):
                self._up_noise = cv2.resize(self.coarse[:192, :192], (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            patch = _smoothstep(self._up_noise, self._thr_up - 0.4, self._thr_up + 0.4)
            a_up = holder * _smoothstep(up, up_thr, up_thr + 0.3) * patch * (0.6 + 0.4 * c)
            a_up = np.maximum(a_up, veg * holder * c * 0.35 * patch)  # snow caught in foliage
            a_up = np.where(veg > 0, _blur(a_up.astype(np.float32), 1.2 * self.scale), a_up)
            alpha = np.maximum(alpha, a_up.astype(np.float32))

        alpha = _blur(alpha, 0.6 * self.scale)[..., None]
        tint = np.array([1.02, 1.0, 0.97], dtype=np.float32)
        snow = (irr * albedo)[..., None] * tint
        wet = (semantic == TAG_ROAD).astype(np.float32) * 0.5 * (1.0 - c) ** 2
        spec = np.clip(lin - _blur(lin, 3.0 * self.scale), 0.0, None) * wet[..., None]
        return lin * (1.0 - alpha) + (snow + spec) * alpha

    def _atmosphere(self, lin: np.ndarray, rng_m: np.ndarray, airlight: np.ndarray) -> np.ndarray:
        if self.beta <= 0.0:
            return lin
        t = np.exp(-self.beta * np.minimum(rng_m, 1e5))[..., None].astype(np.float32)
        return lin * t + airlight * (1.0 - t)

    def _glow(self, lin_clear: np.ndarray, semantic: np.ndarray | None, airlight: np.ndarray) -> np.ndarray:
        if self.fall <= 0.0:
            return np.zeros_like(lin_clear)
        night = night_factor(airlight)
        if night <= 0.0:
            return np.zeros_like(lin_clear)
        y = lin_clear @ _BGR_TO_Y
        thr = np.maximum(0.30, 3.0 * _blur_lr(y, 20.0 * self.scale))
        src = np.clip(y - thr, 0.0, None) * night
        if semantic is not None:
            # Only emitters glow: lamps, lit windows, vehicle lights. Ground pixels are excluded,
            # since bright road markings would otherwise reappear through the snow as halos.
            src = src * (semantic != TAG_SKY) * (1.0 - _GROUND_LUT[semantic])
        src3 = lin_clear * (src / np.maximum(y, 1e-4))[..., None]
        s = self.scale
        halo = 0.55 * _blur_lr(src3, 4.0 * s) + 0.45 * _blur_lr(src3, 16.0 * s)
        return (3.0 * self.fall * halo).astype(np.float32)

    def _particles(self, lin: np.ndarray, airlight: np.ndarray, glow: np.ndarray,
                   v_cam: np.ndarray, dyaw: float, ambient: np.ndarray) -> np.ndarray:
        if not self.n_particles:
            return lin
        p = self.p
        if dyaw:
            c, s = math.cos(-dyaw), math.sin(-dyaw)
            x, y = p[:, 0].copy(), p[:, 1].copy()
            p[:, 0], p[:, 1] = c * x - s * y, s * x + c * y
        self.phase += 0.12
        v_rel = np.empty_like(p)
        v_rel[:, 0] = -v_cam[0]
        v_rel[:, 1] = -v_cam[1] + self.wind_ms + 0.4 * np.sin(self.phase)
        v_rel[:, 2] = -1.0 - 0.3 * np.cos(self.phase * 0.7)
        p += v_rel * self.dt
        out_near = (p[:, 0] < self.x_near) | (np.abs(p[:, 1]) > p[:, 0] * self.tan_half * 1.05)
        out_far = p[:, 0] > self.x_far
        below = p[:, 2] < -self.cam_z
        above = p[:, 2] > p[:, 0] * self.tan_half * 1.4
        if np.any(out_near):
            p[out_near] = self._spawn(int(out_near.sum()), uniform=False)
        if np.any(out_far):
            p[out_far] = self._spawn(int(out_far.sum()), uniform=True)
        if np.any(below):
            p[below, 2] = p[below, 0] * self.tan_half
        if np.any(above):
            p[above, 2] = -self.cam_z + 0.05 + self.rng.uniform(0, 0.5, int(above.sum()))

        exposure = float(np.interp(float(airlight @ _BGR_TO_Y), [0.01, 0.3], [0.018, 0.008]))
        p0, p1 = p, p - v_rel * exposure
        cx, cy = self.w / 2.0, self.h / 2.0
        u0 = cx + self.f_px * p0[:, 1] / p0[:, 0]
        v0 = cy - self.f_px * p0[:, 2] / p0[:, 0]
        x1 = np.maximum(p1[:, 0], 0.2)
        u1 = cx + self.f_px * p1[:, 1] / x1
        v1 = cy - self.f_px * p1[:, 2] / x1
        size_px = self.f_px * self.diam / p0[:, 0]
        coc_px = self.f_px * 0.003 / p0[:, 0]
        sigma = np.sqrt((0.5 * size_px) ** 2 + coc_px ** 2 + 0.35 ** 2)
        opacity = np.clip(0.9 * (size_px ** 2 + 0.4) / (0.4 + size_px ** 2 + 1.5 * coc_px ** 2), 0.0, 0.9)
        big = sigma > 6.0
        opacity = np.where(big, opacity * (6.0 / sigma) ** 2, opacity)
        sigma = np.minimum(sigma, 6.0)

        night = night_factor(airlight)
        head = np.zeros(len(p0), dtype=np.float32)
        if night > 0.0 and math.cos(self.cam_yaw) > 0.3:
            c, s_ = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
            ex = c * p0[:, 0] - s_ * p0[:, 1] + (self.geometry.pos[0] if self.geometry else 0.0) - 2.3
            ey = s_ * p0[:, 0] + c * p0[:, 1]
            ez = p0[:, 2] + self.cam_z - 0.7
            r2 = ex ** 2 + ey ** 2 + ez ** 2
            ang = np.arctan2(np.hypot(ey, ez), np.maximum(ex, 1e-3))
            head = np.where(ex > 0.2, np.minimum(6.0 * np.exp(-(ang / 0.6) ** 2) / np.maximum(r2, 2.0), 1.2), 0.0) * night

        n_samples = 6
        ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
        us = u0[:, None] * (1 - ts) + u1[:, None] * ts
        vs = v0[:, None] * (1 - ts) + v1[:, None] * ts
        streak = np.hypot(u1 - u0, v1 - v0)
        w = np.broadcast_to((opacity * np.minimum(1.0, (1.0 + size_px) / (1.0 + streak)))[:, None] / n_samples, us.shape)
        hw = np.broadcast_to(head[:, None], us.shape) * w
        alpha = np.zeros((self.h, self.w), dtype=np.float32)
        head_map = np.zeros((self.h, self.w), dtype=np.float32)
        npx = self.h * self.w
        for lo, hi in zip((0.0, 0.8, 1.6, 3.0, 4.5), (0.8, 1.6, 3.0, 4.5, 1e9)):
            sel = (sigma >= lo) & (sigma < hi)
            if not np.any(sel):
                continue
            ui = np.round(us[sel]).astype(np.int32).ravel()
            vi = np.round(vs[sel]).astype(np.int32).ravel()
            ok = (ui >= 0) & (ui < self.w) & (vi >= 0) & (vi < self.h)
            flat = vi[ok] * self.w + ui[ok]
            acc = np.bincount(flat, weights=w[sel].ravel()[ok], minlength=npx).astype(np.float32).reshape(self.h, self.w)
            hacc = np.bincount(flat, weights=hw[sel].ravel()[ok], minlength=npx).astype(np.float32).reshape(self.h, self.w)
            sig = float(np.median(sigma[sel]))
            gain = 2.0 * math.pi * sig ** 2
            blur = _blur if sig < 3.0 else _blur_lr
            acc = blur(acc, sig) * gain
            head_map = head_map + blur(hacc, sig) * gain * (1.0 - alpha)
            alpha = alpha + acc * (1.0 - alpha)
        head_rad = (head_map / np.maximum(alpha, 1e-4))[..., None]
        alpha = np.clip(alpha * (1.0 + 1.0 * self.fall), 0.0, 0.95)[..., None]
        warm = np.array([0.92, 0.97, 1.0], dtype=np.float32)
        # A flake is a white diffuse scatterer: lit by the sky and by light reflected from the ground,
        # so it is never darker than the snow-covered ground around it in daylight.
        sky_lit = np.maximum(1.6 * airlight, ambient[..., None] * np.array([1.0, 1.0, 0.98], np.float32))
        radiance = 0.92 * (sky_lit + 1.5 * _blur_lr(glow, 6.0 * self.scale)) + 0.9 * head_rad * warm
        return lin * (1.0 - alpha) + radiance * alpha

    def _lens(self, lin: np.ndarray, airlight: np.ndarray) -> np.ndarray:
        """Snow and water on the lens: soft, slowly melting blobs that blur what is behind."""
        if not self.lens:
            return lin
        target = 14.0 * self.fall ** 1.5 * (1.0 - 0.6 * night_factor(airlight))
        if len(self._lens_blobs) < target and self.rng.uniform() < 0.08 * self.fall:
            r = self.rng.uniform(4.0, 14.0) * self.scale
            self._lens_blobs.append([self.rng.uniform(0, self.w), self.rng.uniform(0, self.h), r, 0.0,
                                     self.rng.uniform(3.0, 9.0)])
        if not self._lens_blobs:
            return lin
        mask = np.zeros((self.h, self.w), np.float32)
        keep = []
        for b in self._lens_blobs:
            b[3] += self.dt
            age, life = b[3], b[4]
            if age > life:
                continue
            keep.append(b)
            strength = min(1.0, age / 0.3) * min(1.0, (life - age) / 1.5)
            cv2.circle(mask, (int(b[0]), int(b[1])), int(b[2]), float(strength), -1, cv2.LINE_AA)
        self._lens_blobs = keep
        mask = _blur(mask, 3.0 * self.scale)[..., None] * 0.85
        soft = _blur_lr(lin, 7.0 * self.scale)
        veil = soft * 0.85 + 0.15 * airlight
        return lin * (1.0 - mask) + veil * mask

    # ------------------------------------------------------------------
    def __call__(self, img_bgr: np.ndarray, semantic: np.ndarray | None = None,
                 pose: EgoPose | None = None, depth: np.ndarray | None = None) -> np.ndarray:
        if img_bgr.shape[:2] != (self.h, self.w):
            raise ValueError(f"expected {(self.h, self.w)}, got {img_bgr.shape[:2]}")
        for name, extra in (("semantic", semantic), ("depth", depth)):
            if extra is not None and extra.shape[:2] != (self.h, self.w):
                raise ValueError(f"{name} image must match the RGB image size")
        v_cam, dyaw = self._ego_motion(pose)
        if self.fall <= 0.0 and self.cover <= 0.0:
            return img_bgr
        lin_clear = _TO_LIN[np.ascontiguousarray(img_bgr)]
        airlight = self._estimate_airlight(lin_clear, semantic)
        lin = self._cover(lin_clear, semantic, pose, depth, airlight)
        if self.fall > 0.0:
            glow = self._glow(lin, semantic, airlight)
            lin = self._atmosphere(lin, self._range(semantic, depth), airlight)
            lin = lin + glow
            # Forward scattering by the snowfall softens fine detail.
            k = 0.35 * self.fall
            lin = lin * (1.0 - k) + _blur(lin, 1.2 * self.scale) * k
            lin = self._particles(lin, airlight, glow, v_cam, dyaw, self._ambient(lin_clear, semantic, airlight))
            lin = self._lens(lin, airlight)
        return _to_srgb(lin)


def levels_from_env(preset: str, fall: str, cover: str) -> tuple[float, float]:
    """Resolve (fall, cover) from a preset name and optional explicit overrides."""
    base_fall, base_cover = PRESETS.get(preset or "off", (0.0, 0.0))
    return (float(fall) if fall not in ("", None) else base_fall,
            float(cover) if cover not in ("", None) else base_cover)
