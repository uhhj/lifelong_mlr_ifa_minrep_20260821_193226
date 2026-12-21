"""Train50 PiPER geometry. Pure NumPy, radians and mm, no hardware interfaces.

The nominal tool offset matches eef4geo and the frozen evaluate.py exactly.
This estimate is not an independent physical calibration.
"""
import numpy as np

DH = ((0., 0., 0., 123.), (-172.22, -90., 0., 0.),
      (-102.78, 0., 285.03, 0.), (0., 90., -21.98, 250.75),
      (0., -90., 0., 0.), (0., 90., 0., 91.))
TIP_MM = (11.359578220352521, 2.539541747091103, 198.68010113799787)
_WRIST_TO_TIP = np.array(TIP_MM) + [0., 0., DH[5][3]]
_OFF2, _OFF3 = np.deg2rad([DH[1][0], DH[2][0]])
_A = DH[2][2]
_B = np.hypot(DH[3][2], DH[3][3])
_PHI = np.arctan2(-DH[3][3], DH[3][2])
_PI = np.pi
_TAU = 2. * _PI


def _six(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1:] != (6,) or not np.isfinite(x).all():
        raise ValueError('Expected six finite coordinates')
    return x


def _mv(R, v):
    return (R @ v[..., None])[..., 0]


def fk(q):
    """Return world position and local-to-world rotation of the nominal tip."""
    q = _six(q)
    R, p = np.eye(3), np.zeros(3)
    for i, (off, twist, length, height) in enumerate(DH):
        x = q[..., i] + np.deg2rad(off)
        c, s = np.cos(x), np.sin(x)
        a, b = np.cos(np.deg2rad(twist)), np.sin(np.deg2rad(twist))
        p = p + _mv(R, np.array([length, -b * height, a * height]))
        M = np.empty(q.shape[:-1] + (3, 3))
        M[..., 0, 0], M[..., 0, 1], M[..., 0, 2] = c, -s, 0.
        M[..., 1, 0], M[..., 1, 1], M[..., 1, 2] = a*s, a*c, -b
        M[..., 2, 0], M[..., 2, 1], M[..., 2, 2] = b*s, b*c, a
        R = R @ M
    return p + _mv(R, np.asarray(TIP_MM)), R
