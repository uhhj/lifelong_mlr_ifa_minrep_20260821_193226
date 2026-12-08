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


def _exp(v):
    K = np.zeros(v.shape[:-1] + (3, 3))
    x, y, z = np.moveaxis(v, -1, 0)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -z, y, -x
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = z, -y, x
    t = np.linalg.norm(v, axis=-1)[..., None, None] / np.pi
    return np.eye(3) + np.sinc(t)*K + .5*np.sinc(.5*t)**2*(K @ K)


def compose(q0, relative):
    """All relative targets refer to the same observation pose, never to one another."""
    p0, R0 = fk(q0)
    relative = _six(relative)
    return p0 + _mv(R0, relative[..., :3]), R0 @ _exp(relative[..., 3:])


def _wrap(x):
    return (x + _PI) % _TAU - _PI


def solve(q0, relative):
    """Analytic inverse with the nearest continuous branch at each step.

    The three wrist axes intersect. Removing the fixed tip and flange leaves
    a planar two-link problem per shoulder, followed by a Z-Y-Z decomposition.
    No output clipping, actuator limits, or projection onto reachable poses.
    """
    q0, relative = _six(q0), _six(relative)
    if q0.shape != (6,) or relative.ndim != 2 or not len(relative):
        raise ValueError('Expected one measured pose and a nonempty action chunk')
    p, R = compose(q0, relative)
    w = p - R @ _WRIST_TO_TIP
    radius = np.hypot(w[:, 0], w[:, 1])
    down = DH[0][3] - w[:, 2]
    phi = np.arctan2(w[:, 1], w[:, 0])
    phi = np.where(radius < 1e-10, q0[0], phi)
    d = (radius*radius + down*down - _A*_A - _B*_B) / (2.*_A*_B)
    bad = np.flatnonzero(np.abs(d) > 1. + 1e-12)
    if len(bad):
        raise ValueError('相对末端目标无实数逆解，块内步号 ' + str((bad+1).tolist()))
    # The max only absorbs floating-point roundoff at a fully extended/folded elbow.
    sin_d = np.sqrt(np.maximum(0., 1.-d*d))[:, None] * [1., -1., 1., -1.]
    dh3 = np.arctan2(sin_d, d[:, None]) - _PHI
    radial = radius[:, None] * [1., 1., -1., -1.]
    dh2 = np.arctan2(down[:, None], radial) - np.arctan2(_B*sin_d, _A + _B*d[:, None])
    j1 = phi[:, None] + [0., 0., _PI, _PI]
    c1, s1 = np.cos(j1), np.sin(j1)
    c, s = np.cos(dh2+dh3), np.sin(dh2+dh3)
    # (Rz(j1) Ry(dh2+dh3))^T R = Rz(j4) Ry(j5) Rz(j6)
    rt = np.empty(j1.shape + (3, 3))
    rt[..., 0, 0], rt[..., 0, 1], rt[..., 0, 2] = c*c1, c*s1, -s
    rt[..., 1, 0], rt[..., 1, 1], rt[..., 1, 2] = -s1, c1, 0.
    rt[..., 2, 0], rt[..., 2, 1], rt[..., 2, 2] = s*c1, s*s1, c
    U = rt @ R[:, None]
    sin5 = np.hypot(U[..., 0, 2], U[..., 1, 2])
    cos5 = U[..., 2, 2]
    j4 = np.arctan2(U[..., 1, 2], U[..., 0, 2])
    j5 = np.arctan2(sin5, cos5)
    # Recover the well-conditioned sum/difference first to avoid amplified
    # roundoff from two independent atan2 evaluations near wrist singularity.
    sign5 = np.where(cos5 >= 0., 1., -1.)
    coupled = np.arctan2(sign5*U[..., 1, 0] - U[..., 0, 1],
                         sign5*U[..., 0, 0] + U[..., 1, 1])
    j6 = sign5*(coupled-j4)
    branches = np.stack((j1, dh2-_OFF2, dh3-_OFF3, j4, j5, j6), axis=-1)
    other = branches.copy()
    other[..., 3] += _PI
    other[..., 4] *= -1.
    other[..., 5] += _PI
    choices = np.concatenate((branches, other), axis=1)
    result = np.empty_like(relative)
    prev = q0
    singular = sin5 < 1e-11
    for i, candidates in enumerate(choices):
        if singular[i].any():
            # At j5=0 only j4+j6 is fixed. At pi only j4-j6 is fixed.
            for k in np.flatnonzero(singular[i]):
                sign = 1. if cos5[i, k] >= 0. else -1.
                angle = np.arctan2(sign*U[i, k, 1, 0], sign*U[i, k, 0, 0])
                half = .5*_wrap(angle-prev[3]-sign*prev[5])
                candidates[k::4, 3] = prev[3]+half
                candidates[k::4, 5] = prev[5]+sign*half
        diff = _wrap(candidates-prev)
        prev = prev + diff[np.argmin(np.sum(diff*diff, axis=1))]
        result[i] = prev
    return result
