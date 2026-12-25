"""Constant-velocity Kalman filter for a batch of boxes, stepped by PTS time.

State per object (8 values): centre x, centre y, width, height, then the rate of each, in
source pixels and pixels per second. A measurement is the centre x, centre y, width and height
of a detection box.

Motion model. Each of the four box coordinates follows the continuous white-noise acceleration
model (CWNA; Bar-Shalom, Li and Kirubarajan, "Estimation with Applications to Tracking and
Navigation", Wiley 2001, section 6.2.2). Over a step of ``dt`` seconds::

    x' = F x,   F = [[I, dt*I], [0, I]]
    Q  = q * [[dt^3/3, dt^2/2], [dt^2/2, dt]]      (per coordinate, spectral density q)

``dt`` is the difference of presentation timestamps in seconds, never a frame count, so
irregular sampling (29.97 fps sources, dropped samples, step-down to 3 or 2 fps) keeps the
velocity in pixels per second.

Scale. All noise terms are proportional to the box scale ``s = sqrt(w*h)`` of the current
estimate, so near (large) and far (small) objects behave alike. With ``a`` the configured
intensity, ``q = (a*s)^2``.

Update. The standard Kalman measurement update with ``H = [I, 0]``::

    S = H P H' + R,  K = P H' S^-1,  x <- x + K (z - H x),  P <- P - K H P

computed for many tracks at once on stacked arrays. The covariance is re-symmetrised after
each update to keep rounding from accumulating.
"""

from __future__ import annotations

import numpy as np

_IDX4 = np.arange(4)
_IDX8 = np.arange(8)
MIN_SIZE_PX = 1.0


def box_scale(wh: np.ndarray) -> np.ndarray:
    """sqrt(w*h) per row of an (N, 2) width/height array, with sizes floored at 1 px."""
    w = np.maximum(wh[:, 0], MIN_SIZE_PX)
    h = np.maximum(wh[:, 1], MIN_SIZE_PX)
    return np.sqrt(w * h)


class BoxKalman:
    """Batched constant-velocity Kalman filter (see module docstring)."""

    def __init__(self, meas_pos_std: float, meas_size_std: float, accel_pos_std: float, accel_size_std: float,
                 init_vel_pos_std: float, init_vel_size_std: float) -> None:
        self._meas = np.array([meas_pos_std, meas_pos_std, meas_size_std, meas_size_std], np.float64) ** 2
        self._accel = np.array([accel_pos_std, accel_pos_std, accel_size_std, accel_size_std], np.float64) ** 2
        self._init = np.array([meas_pos_std, meas_pos_std, meas_size_std, meas_size_std,
                               init_vel_pos_std, init_vel_pos_std, init_vel_size_std, init_vel_size_std],
                              np.float64) ** 2

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """New states from (K, 4) measurements [cx, cy, w, h]: zero velocity, wide velocity prior."""
        k = z.shape[0]
        mean = np.zeros((k, 8), np.float64)
        mean[:, :4] = z
        s2 = box_scale(z[:, 2:4]) ** 2
        cov = np.zeros((k, 8, 8), np.float64)
        cov[:, _IDX8, _IDX8] = s2[:, None] * self._init[None, :]
        return mean, cov

    def predict(self, mean: np.ndarray, cov: np.ndarray, dt: float) -> None:
        """Advance (N, 8) means and (N, 8, 8) covariances by ``dt`` seconds, in place."""
        if dt <= 0.0 or mean.shape[0] == 0:
            return
        mean[:, :4] += dt * mean[:, 4:]
        np.maximum(mean[:, 2:4], MIN_SIZE_PX, out=mean[:, 2:4])
        # F P F' for F = [[I, dt I], [0, I]], written per 4x4 block: P = [[A, B], [B', C]].
        a = cov[:, :4, :4]
        b = cov[:, :4, 4:]
        c = cov[:, 4:, 4:]
        new_b = b + dt * c
        new_a = a + dt * (b + b.transpose(0, 2, 1)) + (dt * dt) * c
        cov[:, :4, :4] = new_a
        cov[:, :4, 4:] = new_b
        cov[:, 4:, :4] = new_b.transpose(0, 2, 1)
        # Process noise, diagonal per coordinate pair (CWNA).
        q = (box_scale(mean[:, 2:4]) ** 2)[:, None] * self._accel[None, :]
        cov[:, _IDX4, _IDX4] += q * (dt ** 3 / 3.0)
        cross = q * (dt * dt / 2.0)
        cov[:, _IDX4, _IDX4 + 4] += cross
        cov[:, _IDX4 + 4, _IDX4] += cross
        cov[:, _IDX4 + 4, _IDX4 + 4] += q * dt

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Measurement update of (K, 8) means and (K, 8, 8) covariances with (K, 4) boxes.

        Returns new arrays; the inputs are not modified.
        """
        if mean.shape[0] == 0:
            return mean.copy(), cov.copy()
        r = (box_scale(mean[:, 2:4]) ** 2)[:, None] * self._meas[None, :]
        s = cov[:, :4, :4].copy()
        s[:, _IDX4, _IDX4] += r
        pht = cov[:, :, :4]                                   # P H'      (K, 8, 4)
        gain = pht @ np.linalg.inv(s)                         # K         (K, 8, 4)
        innov = z - mean[:, :4]                               # z - H x   (K, 4)
        new_mean = mean + (gain @ innov[:, :, None])[:, :, 0]
        new_cov = cov - gain @ pht.transpose(0, 2, 1)         # P - K H P
        new_cov = 0.5 * (new_cov + new_cov.transpose(0, 2, 1))
        np.maximum(new_mean[:, 2:4], MIN_SIZE_PX, out=new_mean[:, 2:4])
        return new_mean, new_cov


def xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes, dtype=np.float64)
    out[:, 0] = 0.5 * (boxes[:, 0] + boxes[:, 2])
    out[:, 1] = 0.5 * (boxes[:, 1] + boxes[:, 3])
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    return out


def cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    """(N, >=4) [cx, cy, w, h, ...] -> (N, 4) [x1, y1, x2, y2]."""
    out = np.empty((state.shape[0], 4), np.float64)
    half_w = 0.5 * state[:, 2]
    half_h = 0.5 * state[:, 3]
    out[:, 0] = state[:, 0] - half_w
    out[:, 1] = state[:, 1] - half_h
    out[:, 2] = state[:, 0] + half_w
    out[:, 3] = state[:, 1] + half_h
    return out
