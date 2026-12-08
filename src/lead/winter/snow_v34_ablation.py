"""Image-space snow model v3 for closed-loop camera perturbation.

v3 keeps the interface of v2.1 (``SnowRenderer``, ``CameraGeometry``,
``EgoPose``, ``PRESETS``, ``levels_from_env``, ``_COVER_LUT``) and changes how
light is handled. v2.1 added snow with a fixed minimum brightness and a fixed
grey haze, which lifted night scenes towards dusk. v3 composes everything in
linear light and ties every added term to the light that is actually present:

    * Ground cover: snow radiance = local irradiance x snow albedo. Irradiance
      is estimated from the clear image divided by a per-class albedo of the
      underlying surface, so snow is bright under street lamps and dark in
      unlit areas. Roads get compacted slush (lower albedo) with wheel tracks,
      sidewalks and terrain get fresh snow. Coverage is world-anchored and
      softer than in v2.1, with fine grain instead of hard patches.
    * Atmosphere: Koschmieder's law, I = J t + A (1 - t), t = exp(-beta d).
      Depth d comes from the ground-plane projection; pixels above the ground
      inherit the distance of the ground contact point in their column, and sky
      pixels get t = 0. The airlight A is estimated from the scene (dark at
      night) and smoothed over time. Snowfall visibility sets beta.
    * Glow: light from bright non-sky sources is scattered by the snow into
      halos, which dominate the look of snowfall at night.
    * Falling snow: particles live in 3D in the camera frame, fall at about
      1 m/s, drift with wind and move with the ego vehicle, which is estimated
      from consecutive poses. They are projected with the camera model, drawn
      as motion streaks over the exposure time, and lit by the airlight and the
      glow map, so unlit flakes at night are nearly invisible.

The particle density is a rendering choice, not a physical number concentration:
far flakes are sub-pixel and their effect is represented by the extinction term.

The semantic image and the ego pose are privileged simulator information. They
are used only to render the perturbation and are never passed to the policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

VERSION = "3.4"

# CARLA 0.9.14+ semantic tags (CityScapes-based palette).
TAG_ROAD = 1
TAG_SIDEWALK = 2
TAG_TERRAIN = 10
TAG_SKY = 11
TAG_ROADLINE = 24
TAG_GROUND = 25

# Maximum cover strength per class (kept from v2.1; also used for mask dumps).
_COVER_LUT = np.zeros(256, dtype=np.float32)
_COVER_LUT[TAG_ROAD] = 0.80
_COVER_LUT[TAG_ROADLINE] = 0.80
_COVER_LUT[TAG_SIDEWALK] = 1.00
_COVER_LUT[TAG_TERRAIN] = 1.00
_COVER_LUT[TAG_GROUND] = 1.00
_ROAD_LUT = np.zeros(256, dtype=np.float32)
_ROAD_LUT[TAG_ROAD] = 1.0
_ROAD_LUT[TAG_ROADLINE] = 1.0
_GROUND_LUT = (_COVER_LUT > 0).astype(np.float32)

# Approximate diffuse albedo of the clear surface, used to turn observed
# brightness into irradiance. Values are typical, not measured in CARLA.
_ALBEDO_LUT = np.full(256, 0.20, dtype=np.float32)
_ALBEDO_LUT[TAG_ROAD] = 0.12
_ALBEDO_LUT[TAG_ROADLINE] = 0.45
_ALBEDO_LUT[TAG_SIDEWALK] = 0.25
_ALBEDO_LUT[TAG_TERRAIN] = 0.18
_ALBEDO_LUT[TAG_GROUND] = 0.20

SNOW_ALBEDO_FRESH = 0.85
SNOW_ALBEDO_SLUSH = 0.60
SNOW_ALBEDO_TRACK = 0.28

# Named severity levels: (fall, cover). Fall controls falling snow, the
# atmosphere and the glow; cover controls snow on the ground.
PRESETS: dict[str, tuple[float, float]] = {
    "off": (0.0, 0.0),
    "light": (0.3, 0.3),
    "medium": (0.6, 0.6),
    "heavy": (0.9, 0.9),
    "fall_only": (0.6, 0.0),
    "cover_only": (0.0, 0.6),
}

_BGR_TO_Y = np.array([0.114, 0.587, 0.299], dtype=np.float32)
_GAMMA = 2.2


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def night_factor(airlight: np.ndarray) -> float:
    """1 at night, 0 in daylight, from the airlight luminance."""
    y = float(airlight @ _BGR_TO_Y)
    return float(np.clip((0.15 - y) / (0.15 - 0.02), 0.0, 1.0))


def visibility_m(fall: float) -> float:
    """Meteorological optical range for a snowfall level, halving every 0.3 of fall.

    Presets land in the visibility-based intensity classes of AIM 7-1-17
    (light > 805 m, moderate 402-805 m, heavy <= 402 m): light 1200 m,
    medium 600 m, heavy 300 m.
    """
    return 2400.0 * 2.0 ** (-_clip01(fall) / 0.3)


@dataclass(frozen=True)
class EgoPose:
    """Ego pose in the CARLA world frame (metres, degrees)."""

    x: float
    y: float
    yaw_deg: float


class CameraGeometry:
    """Ground-plane projection of every pixel of a pinhole camera.

    Uses the CARLA convention: x forward, y right, z up; rotation as
    (roll, pitch, yaw) in degrees. The ground is assumed flat at z = 0 in the ego
    frame (vehicle origin on the ground), which is adequate for texturing.
    """

    def __init__(self, width: int, height: int, fov_deg: float, pos: tuple, rot: tuple,
                 max_range_m: float = 120.0) -> None:
        self.width, self.height = int(width), int(height)
        self.f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.pos = tuple(float(p) for p in pos)
        self.rot = tuple(float(r) for r in rot)
        uu, vv = np.meshgrid(np.arange(width, dtype=np.float32) + 0.5,
                             np.arange(height, dtype=np.float32) + 0.5)
        rx = np.ones_like(uu)
        ry = (uu - width / 2.0) / self.f
        rz = -(vv - height / 2.0) / self.f
        pitch, yaw = math.radians(rot[1]), math.radians(rot[2])
        x1 = rx * math.cos(pitch) - rz * math.sin(pitch)
        z1 = rx * math.sin(pitch) + rz * math.cos(pitch)
        x2 = x1 * math.cos(yaw) - ry * math.sin(yaw)
        y2 = x1 * math.sin(yaw) + ry * math.cos(yaw)
        height_m = float(pos[2])
        valid = z1 < -1e-3
        t = np.where(valid, height_m / np.maximum(-z1, 1e-3), 0.0)
        self.gx = (pos[0] + t * x2).astype(np.float32)
        self.gy = (pos[1] + t * y2).astype(np.float32)
        # Range along the ray (not only horizontal), used for extinction.
        self.dist = np.hypot(self.gx, self.gy).astype(np.float32)
        self.ray_len = (t * np.sqrt(x2 ** 2 + y2 ** 2 + z1 ** 2)).astype(np.float32)
        self.valid = valid & (self.dist < max_range_m)

    def world(self, pose: EgoPose) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(math.radians(pose.yaw_deg)), math.sin(math.radians(pose.yaw_deg))
        wx = pose.x + c * self.gx - s * self.gy
        wy = pose.y + s * self.gx + c * self.gy
        return wx, wy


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


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), max(float(sigma), 0.3))


def _blur_lr(img: np.ndarray, sigma_x: float, sigma_y: float | None = None) -> np.ndarray:
    """Gaussian blur computed at half resolution; adequate for sigma >= 3 px."""
    sigma_y = sigma_x if sigma_y is None else sigma_y
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=max(sigma_x / 2.0, 0.3), sigmaY=max(sigma_y / 2.0, 0.3))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


_TO_LIN = ((np.arange(256, dtype=np.float32) / 255.0) ** _GAMMA).astype(np.float32)
_TO_SRGB = (np.clip((np.arange(4096, dtype=np.float32) / 4095.0) ** (1.0 / _GAMMA), 0, 1) * 255.0 + 0.5).astype(np.uint8)


def _to_srgb(lin: np.ndarray) -> np.ndarray:
    idx = np.clip(lin * 4095.0 + 0.5, 0, 4095).astype(np.int32)
    return _TO_SRGB[idx]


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
        tracks: float = 0.55,
        wind: float = 0.15,
        fov_deg: float = 60.0,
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
        # Fine grain at 4x the spatial frequency, stored next to the coarse field.
        idx = (np.arange(noise_size) * 4) % noise_size
        self._noise2 = np.ascontiguousarray(np.dstack([self.coarse, fine[np.ix_(idx, idx)]]).astype(np.float32))
        self.tracks = _clip01(tracks)
        self.wind_ms = 3.0 * wind  # lateral wind in m/s
        self.beta = 3.0 / visibility_m(self.fall) if self.fall > 0 else 0.0
        self.f_px = geometry.f if geometry is not None else self.w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        self.cam_yaw = math.radians(geometry.rot[2]) if geometry is not None else 0.0
        self.cam_z = geometry.pos[2] if geometry is not None else 2.25
        self.rng = np.random.default_rng(particle_seed)
        self._prev_pose: EgoPose | None = None
        self._airlight: np.ndarray | None = None
        self._kappa = 0.0  # path curvature estimate (1/m), positive to the right

        # Column-fill index used to give objects the distance of their ground contact.
        self._rows = np.arange(self.h, dtype=np.int32)[:, None]

        # Coverage threshold: the coarse-noise quantile that leaves the target share uncovered.
        target = 0.45 + 0.50 * self.cover
        self._thr = float(np.quantile(self.coarse[::4, ::4], 1.0 - target))

        if geometry is not None:
            self._track_fade = (np.clip(1.0 - (geometry.dist - 25.0) / 25.0, 0.0, 1.0) * geometry.valid).astype(np.float32)
            self._gx2 = (geometry.gx ** 2 / 2.0).astype(np.float32)
        else:
            self._track_fade = None

        # 3D particles in the camera frame (x forward, y right, z up), metres.
        self.x_near, self.x_far = 0.7, 15.0
        self.n_particles = int(round(3000 * self.fall * (self.h * self.w) / (384 * 384))) if self.fall > 0 else 0
        self.tan_half = (self.w / 2.0) / self.f_px * 1.15
        if self.n_particles:
            self.p = self._spawn(self.n_particles, uniform=True)
            # Flake (aggregate) diameter in metres, log-normal around 8 mm.
            self.diam = np.clip(self.rng.lognormal(math.log(0.008), 0.45, self.n_particles), 0.002, 0.025)
            self.phase = self.rng.uniform(0, 2 * np.pi, self.n_particles)

    # ------------------------------------------------------------------
    def _spawn(self, n: int, uniform: bool) -> np.ndarray:
        """In the frustum volume (uniform=True) or entering it from the top or the far end."""
        if uniform:
            # Denser near the camera than a uniform volume density would give:
            # near flakes dominate the image, far ones are covered by extinction.
            u = self.rng.uniform(0.0, 1.0, n)
            x = self.x_near + (self.x_far - self.x_near) * u ** 1.3
            z = self.rng.uniform(-1.0, 1.0, n) * x * self.tan_half
        else:
            u = self.rng.uniform(0.0, 1.0, n)
            x = self.x_near + (self.x_far - self.x_near) * u ** 1.3
            top = self.rng.uniform(0.0, 1.0, n) < 0.5
            x = np.where(top, x, self.rng.uniform(0.85 * self.x_far, self.x_far, n))
            z = np.where(top, self.rng.uniform(0.85, 1.0, n), self.rng.uniform(-1.0, 1.0, n)) * x * self.tan_half
        y = self.rng.uniform(-1.0, 1.0, n) * x * self.tan_half
        z = np.maximum(z, -self.cam_z + 0.05)
        return np.stack([x, y, z], axis=1).astype(np.float32)

    def _ego_motion(self, pose: EgoPose | None) -> tuple[np.ndarray, float]:
        """Ego velocity in the camera frame (m/s) and yaw change (rad) since the last frame."""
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
        if np.hypot(v_cam[0], v_cam[1]) > 60.0:  # teleport or respawn
            return np.zeros(3, dtype=np.float32), 0.0
        return v_cam, dyaw

    # ------------------------------------------------------------------
    def _depth(self, semantic: np.ndarray | None) -> np.ndarray:
        """Range per pixel in metres; ground contact distance for objects; inf for sky."""
        g = self.geometry
        if g is None:
            rows = np.linspace(0.0, 1.0, self.h, dtype=np.float32)[:, None]
            d = np.where(rows > 0.5, 2.25 / np.maximum(rows - 0.5, 1e-3) * 0.5, 1e4)
            return np.broadcast_to(d, (self.h, self.w)).astype(np.float32)
        if semantic is None:
            return np.where(g.valid, g.ray_len, 300.0).astype(np.float32)
        ground = (_GROUND_LUT[semantic] > 0) & g.valid
        # Fill each column upwards from the nearest ground pixel below.
        flipped = ground[::-1]
        idx = np.where(flipped, self._rows, 0)
        idx = np.maximum.accumulate(idx, axis=0)
        seen = np.maximum.accumulate(flipped, axis=0)
        ray = g.ray_len[::-1]
        d = np.take_along_axis(ray, idx, axis=0)
        d = np.where(seen, d, 300.0)[::-1]
        # Column filling gives streaks where contacts are occluded; smooth in log space.
        s = self.scale
        logd = _blur_lr(np.log(np.maximum(d, 0.5)).astype(np.float32), 12.0 * s, 3.0 * s)
        d = np.where(ground, g.ray_len, np.exp(logd))
        d = np.where(semantic == TAG_SKY, np.inf, d)
        return d.astype(np.float32)

    def _estimate_airlight(self, lin: np.ndarray, semantic: np.ndarray | None) -> np.ndarray:
        """Airlight colour (linear BGR): desaturated mean of the sky or the upper image."""
        if semantic is not None and np.count_nonzero(semantic == TAG_SKY) > 0.02 * semantic.size:
            px = lin[::2, ::2][semantic[::2, ::2] == TAG_SKY]
        else:
            px = lin[: self.h // 4: 2, ::2].reshape(-1, 3)
        mean = px.mean(axis=0)
        lum = float(np.percentile(px @ _BGR_TO_Y, 60))
        neutral = np.array([1.03, 1.0, 0.96], dtype=np.float32)
        colour = mean / max(float(mean @ _BGR_TO_Y), 1e-6)
        a = np.clip(lum, 0.004, 0.85) * (0.25 * colour + 0.75 * neutral)
        if self._airlight is None:
            self._airlight = a.astype(np.float32)
        else:
            self._airlight = (0.9 * self._airlight + 0.1 * a).astype(np.float32)
        return self._airlight

    def _cover_fields(self, pose: EgoPose | None, r0: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """World-anchored coverage (0..1) and fine grain (z-scored) for rows r0 and below."""
        g = self.geometry
        rows = self.h - r0
        if g is None or pose is None:
            return np.full((rows, self.w), 0.8, np.float32), np.zeros((rows, self.w), np.float32)
        c, s_ = math.cos(math.radians(pose.yaw_deg)), math.sin(math.radians(pose.yaw_deg))
        gx, gy = g.gx[r0:], g.gy[r0:]
        wx = pose.x + c * gx - s_ * gy
        wy = pose.y + s_ * gx + c * gy
        mx = np.mod(wx / self.noise_res_m, self.noise_size).astype(np.float32)
        my = np.mod(wy / self.noise_res_m, self.noise_size).astype(np.float32)
        both = cv2.remap(self._noise2, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        coarse, fine = both[..., 0], both[..., 1]
        detail = np.clip(1.0 - (g.dist[r0:] - 25.0) / 45.0, 0.0, 1.0) * g.valid[r0:]
        coverage = 1.0 / (1.0 + np.exp(-(coarse * detail - self._thr) / 0.6))
        return coverage.astype(np.float32), (fine * detail).astype(np.float32)

    # ------------------------------------------------------------------
    def _ground_cover(self, lin: np.ndarray, semantic: np.ndarray | None, pose: EgoPose | None,
                      airlight: np.ndarray) -> np.ndarray:
        c = self.cover
        if c <= 0.0 or semantic is None:
            return lin
        # Only rows that contain ground (plus a margin for the blurs) need work.
        has_ground = np.flatnonzero((_GROUND_LUT[semantic] > 0).any(axis=1))
        if has_ground.size == 0:
            return lin
        r0 = max(0, int(has_ground[0]) - 8)
        full, lin, semantic = lin, lin[r0:], semantic[r0:]
        ground = _GROUND_LUT[semantic]
        road = _ROAD_LUT[semantic]
        coverage, grain = self._cover_fields(pose, r0)

        # Irradiance from the clear image: observed radiance / underlying albedo.
        sig = 2.0 * self.scale
        y = lin @ _BGR_TO_Y
        alb = _ALBEDO_LUT[semantic]
        irr = _blur(y * ground, sig) / np.maximum(_blur(alb * ground, sig), 0.03)
        # Snow also receives diffuse sky light; the airlight is a proxy for it.
        irr = np.clip(np.maximum(irr, 1.2 * float(airlight @ _BGR_TO_Y)), 0.0, 1.25)

        track = self._tracks(coverage, grain, r0) * road
        track = track * self.tracks
        albedo = np.where(road > 0, SNOW_ALBEDO_SLUSH, SNOW_ALBEDO_FRESH)
        albedo = albedo * (1.0 - track) + SNOW_ALBEDO_TRACK * track
        albedo = albedo * (1.0 + 0.07 * grain)

        a_road = (0.40 + 0.55 * c) * (0.45 + 0.55 * coverage) * (1.0 - 0.6 * track)
        a_other = (0.55 + 0.45 * c) * (0.75 + 0.25 * coverage)
        alpha = np.where(road > 0, a_road, a_other) * ground
        alpha = _blur(alpha.astype(np.float32), 0.7 * self.scale)[..., None]

        tint = np.array([1.02, 1.0, 0.97], dtype=np.float32)
        snow = (irr * albedo)[..., None] * tint
        # Wet slush keeps part of the specular reflections of the clear road.
        spec = np.clip(lin - _blur(lin, 3.0 * self.scale), 0.0, None) * (road * 0.6)[..., None]
        out = full.copy()
        out[r0:] = lin * (1.0 - alpha) + (snow + spec) * alpha
        return out

    def _tracks(self, coverage: np.ndarray, grain: np.ndarray, r0: int = 0) -> np.ndarray:
        """Wheel tracks at +/- 0.8 m around the predicted path (constant curvature)."""
        g = self.geometry
        if g is None or self._track_fade is None:
            return np.zeros_like(coverage)
        lateral_c = g.gy[r0:] - self._kappa * self._gx2[r0:]
        lateral = np.minimum(np.abs(lateral_c - 0.8), np.abs(lateral_c + 0.8))
        width = 0.30 + 0.20 * coverage
        tr = np.exp(-(lateral / width) ** 2) * self._track_fade[r0:]
        return (tr * np.clip(0.7 + 0.3 * grain, 0.0, 1.0) * (0.5 + 0.5 * coverage)).astype(np.float32)

    def _atmosphere(self, lin: np.ndarray, semantic: np.ndarray | None, airlight: np.ndarray) -> np.ndarray:
        if self.beta <= 0.0:
            return lin
        d = self._depth(semantic)
        t = np.exp(-self.beta * np.minimum(d, 1e5))[..., None].astype(np.float32)
        return lin * t + airlight * (1.0 - t)

    def _glow(self, lin_clear: np.ndarray, semantic: np.ndarray | None, airlight: np.ndarray) -> np.ndarray:
        """Halo map (linear BGR) from bright non-sky sources scattered by the snowfall."""
        if self.fall <= 0.0:
            return np.zeros_like(lin_clear)
        night = night_factor(airlight)
        if night <= 0.0:
            return np.zeros_like(lin_clear)
        y = lin_clear @ _BGR_TO_Y
        # Sources must be bright in absolute terms and relative to their surroundings.
        thr = np.maximum(0.30, 3.0 * _blur_lr(y, 20.0 * self.scale))
        src = np.clip(y - thr, 0.0, None) * night
        if semantic is not None:
            src = src * (semantic != TAG_SKY)
        src3 = lin_clear * (src / np.maximum(y, 1e-4))[..., None]
        s = self.scale
        halo = 0.55 * _blur_lr(src3, 4.0 * s) + 0.45 * _blur_lr(src3, 14.0 * s)
        return (2.2 * self.fall * halo).astype(np.float32)

    def _particles(self, lin: np.ndarray, airlight: np.ndarray, glow: np.ndarray,
                   v_cam: np.ndarray, dyaw: float) -> np.ndarray:
        if not self.n_particles:
            return lin
        p = self.p
        # Rotate with the ego yaw change (particles are fixed in the world).
        if dyaw:
            c, s = math.cos(-dyaw), math.sin(-dyaw)
            x, y = p[:, 0].copy(), p[:, 1].copy()
            p[:, 0], p[:, 1] = c * x - s * y, s * x + c * y
        self.phase += 0.12
        v_rel = np.empty_like(p)
        v_rel[:, 0] = -v_cam[0]
        v_rel[:, 1] = -v_cam[1] + self.wind_ms + 0.35 * np.sin(self.phase)
        v_rel[:, 2] = -1.0 - 0.25 * np.cos(self.phase * 0.7)
        p += v_rel * self.dt

        # Respawn particles that left the volume.
        out_near = (p[:, 0] < self.x_near) | (np.abs(p[:, 1]) > p[:, 0] * self.tan_half * 1.05)
        out_far = p[:, 0] > self.x_far
        below = p[:, 2] < -self.cam_z
        above = p[:, 2] > p[:, 0] * self.tan_half * 1.05
        if np.any(out_near):
            p[out_near] = self._spawn(int(out_near.sum()), uniform=False)
        if np.any(out_far):
            p[out_far] = self._spawn(int(out_far.sum()), uniform=True)
        if np.any(below):
            p[below, 2] = p[below, 0] * self.tan_half
        if np.any(above):
            p[above, 2] = -self.cam_z + 0.05 + self.rng.uniform(0, 0.5, int(above.sum()))

        # Exposure time: longer in the dark, as an auto-exposed camera would choose.
        exposure = float(np.interp(float(airlight @ _BGR_TO_Y), [0.01, 0.3], [0.033, 0.006]))
        p0 = p
        p1 = p - v_rel * exposure
        cx, cy = self.w / 2.0, self.h / 2.0
        u0 = cx + self.f_px * p0[:, 1] / p0[:, 0]
        v0 = cy - self.f_px * p0[:, 2] / p0[:, 0]
        x1 = np.maximum(p1[:, 0], 0.2)
        u1 = cx + self.f_px * p1[:, 1] / x1
        v1 = cy - self.f_px * p1[:, 2] / x1
        size_px = self.f_px * self.diam / p0[:, 0]
        coc_px = self.f_px * 0.002 / p0[:, 0]  # defocus for a ~2 mm aperture focused far
        sigma = np.sqrt((0.5 * size_px) ** 2 + coc_px ** 2 + 0.35 ** 2)
        # Opacity: projected area relative to the blur footprint, capped.
        opacity = np.clip(0.8 * (size_px ** 2 + 0.3) / (0.3 + size_px ** 2 + 2.0 * coc_px ** 2), 0.0, 0.8)
        big = sigma > 2.5
        opacity = np.where(big, opacity * (2.5 / sigma) ** 2, opacity)
        sigma = np.minimum(sigma, 2.5)

        # Ego headlights light the flakes in front of the car (low beam, about +/- 25 deg).
        # CARLA's ego drives without lights, so this term is added only for the flakes.
        night = night_factor(airlight)
        head = np.zeros(len(p0), dtype=np.float32)
        if night > 0.0 and math.cos(self.cam_yaw) > 0.3:
            c, s_ = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
            ex = c * p0[:, 0] - s_ * p0[:, 1] + (self.geometry.pos[0] if self.geometry else 0.0) - 2.3
            ey = s_ * p0[:, 0] + c * p0[:, 1]
            ez = p0[:, 2] + self.cam_z - 0.7
            r2 = ex ** 2 + ey ** 2 + ez ** 2
            ang = np.arctan2(np.hypot(ey, ez), np.maximum(ex, 1e-3))
            head = np.where(ex > 0.2, 6.0 * np.exp(-(ang / 0.6) ** 2) / np.maximum(r2, 1.0), 0.0) * night

        n_samples = 6
        ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
        us = u0[:, None] * (1 - ts) + u1[:, None] * ts
        vs = v0[:, None] * (1 - ts) + v1[:, None] * ts
        streak = np.hypot(u1 - u0, v1 - v0)
        w = (opacity * np.minimum(1.0, (1.0 + size_px) / (1.0 + streak)))[:, None] / n_samples
        w = np.broadcast_to(w, us.shape)

        hw = np.broadcast_to(head[:, None], us.shape) * w
        alpha = np.zeros((self.h, self.w), dtype=np.float32)
        head_map = np.zeros((self.h, self.w), dtype=np.float32)
        edges = (0.0, 0.8, 1.6, 3.0, 1e9)
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (sigma >= lo) & (sigma < hi)
            if not np.any(sel):
                continue
            ui = np.round(us[sel]).astype(np.int32).ravel()
            vi = np.round(vs[sel]).astype(np.int32).ravel()
            ok = (ui >= 0) & (ui < self.w) & (vi >= 0) & (vi < self.h)
            flat = vi[ok] * self.w + ui[ok]
            npx = self.h * self.w
            acc = np.bincount(flat, weights=w[sel].ravel()[ok], minlength=npx).astype(np.float32).reshape(self.h, self.w)
            hacc = np.bincount(flat, weights=hw[sel].ravel()[ok], minlength=npx).astype(np.float32).reshape(self.h, self.w)
            sig = float(np.median(sigma[sel]))
            # Gaussian blur preserves the sum; rescale so a single flake keeps its opacity.
            gain = 2.0 * math.pi * sig ** 2
            acc = _blur(acc, sig) * gain
            head_map = head_map + _blur(hacc, sig) * gain * (1.0 - alpha)
            alpha = alpha + acc * (1.0 - alpha)
        head_rad = (head_map / np.maximum(alpha, 1e-4))[..., None]
        alpha = np.clip(alpha * (0.9 + 0.8 * self.fall), 0.0, 0.92)[..., None]

        # Flake radiance: ambient (airlight), nearby light sources and the ego headlights.
        warm = np.array([0.92, 0.97, 1.0], dtype=np.float32)
        radiance = 0.9 * (1.6 * airlight + 1.5 * _blur_lr(glow, 6.0 * self.scale)) + 0.9 * head_rad * warm
        return lin * (1.0 - alpha) + radiance * alpha

    # ------------------------------------------------------------------
    def __call__(self, img_bgr: np.ndarray, semantic: np.ndarray | None = None,
                 pose: EgoPose | None = None) -> np.ndarray:
        if img_bgr.shape[:2] != (self.h, self.w):
            raise ValueError(f"expected {(self.h, self.w)}, got {img_bgr.shape[:2]}")
        if semantic is not None and semantic.shape[:2] != (self.h, self.w):
            raise ValueError("semantic image must match the RGB image size")
        v_cam, dyaw = self._ego_motion(pose)
        if self.fall <= 0.0 and self.cover <= 0.0:
            return img_bgr
        lin_clear = _TO_LIN[np.ascontiguousarray(img_bgr)]
        airlight = self._estimate_airlight(lin_clear, semantic)
        lin = self._ground_cover(lin_clear, semantic, pose, airlight)
        lin = self._atmosphere(lin, semantic, airlight)
        glow = self._glow(lin_clear, semantic, airlight)
        lin = lin + glow
        lin = self._particles(lin, airlight, glow, v_cam, dyaw)
        return _to_srgb(lin)


def levels_from_env(preset: str, fall: str, cover: str) -> tuple[float, float]:
    """Resolve (fall, cover) from a preset name and optional explicit overrides."""
    base_fall, base_cover = PRESETS.get(preset or "off", (0.0, 0.0))
    return (float(fall) if fall not in ("", None) else base_fall,
            float(cover) if cover not in ("", None) else base_cover)

# Ablation presets for previews only: falling snow without ground cover and vice versa.
PRESETS.update({
    "fall_light": (0.3, 0.0), "fall_medium": (0.6, 0.0), "fall_heavy": (0.9, 0.0),
    "cover_light": (0.0, 0.3), "cover_medium": (0.0, 0.6), "cover_heavy": (0.0, 0.9),
})
