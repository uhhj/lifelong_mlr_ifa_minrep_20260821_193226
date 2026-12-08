"""Offline I1 geometry. Angles in rad, lengths in mm, final frame at nominal tip.

Use the original experiment's evaluate module. Its B1 tool offset is a scoring
convention, not a measured I1 hand-eye calibration. Batch axes broadcast, e.g.
relative(q_obs[:, None, :6], q_target[:, :, :6]) for a full action chunk.
"""
import numpy as np
import evaluate as ev


def _six(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1:] != (6,):
        raise ValueError("Expected six coordinates on the last axis")
    return x


def _T(x):
    return np.swapaxes(x, -2, -1)


def _mv(R, v):
    return (R @ v[..., None])[..., 0]


def fk(q6):
    """World position and local-to-world orientation of the nominal gripper."""
    q = _six(q6)
    R, p = np.eye(3), np.zeros(3)
    for i, (off, twist, length, height) in enumerate(ev.DH):
        x = q[..., i] + np.deg2rad(off)
        c, s = np.cos(x), np.sin(x)
        a, b = np.cos(np.deg2rad(twist)), np.sin(np.deg2rad(twist))
        p = p + _mv(R, np.array([length, -b * height, a * height]))
        M = np.empty(q.shape[:-1] + (3, 3))
        M[..., 0, 0], M[..., 0, 1], M[..., 0, 2] = c, -s, 0.
        M[..., 1, 0], M[..., 1, 1], M[..., 1, 2] = a*s, a*c, -b
        M[..., 2, 0], M[..., 2, 1], M[..., 2, 2] = b*s, b*c, a
        R = R @ M
    return p + _mv(R, np.asarray(ev.TIP_MM)), R


def _log(R):
    # The four rows below are 4*q_i*q for unit quaternion q=(w,x,y,z).
    # Select its largest component to stay well conditioned near both 0 and pi.
    a, b, c = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    x = R[..., 2, 1] - R[..., 1, 2]
    y = R[..., 0, 2] - R[..., 2, 0]
    z = R[..., 1, 0] - R[..., 0, 1]
    xy = R[..., 0, 1] + R[..., 1, 0]
    xz = R[..., 0, 2] + R[..., 2, 0]
    yz = R[..., 1, 2] + R[..., 2, 1]
    A = np.stack([1+a+b+c, x, y, z, x, 1+a-b-c, xy, xz,
                  y, xy, 1-a+b-c, yz, z, xz, yz, 1-a-b+c], -1).reshape(-1, 4, 4)
    k = np.argmax(np.diagonal(A, axis1=-2, axis2=-1), axis=-1)
    q = A[np.arange(k.size), k].reshape(R.shape[:-2] + (4,))
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    theta = 2 * np.arctan2(n, q[..., :1])
    return v * np.divide(theta, n, out=np.zeros_like(n), where=n > 0)


def _exp(v):
    # Rodrigues formula with analytic limits at zero.
    K = np.zeros(v.shape[:-1] + (3, 3))
    x, y, z = np.moveaxis(v, -1, 0)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -z, y, -x
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = z, -y, x
    t = np.linalg.norm(v, axis=-1)[..., None, None] / np.pi
    return np.eye(3) + np.sinc(t)*K + .5*np.sinc(.5*t)**2*(K @ K)


def relative(q0, q1):
    """Translation in the reference tool frame and principal local rotation vector."""
    p0, R0 = fk(q0)
    p1, R1 = fk(q1)
    return np.concatenate((_mv(_T(R0), p1-p0), _log(_T(R0) @ R1)), axis=-1)


def compose(q0, rel):
    """Decode a local action relative to measured q0. No IK or actuator calls."""
    p0, R0 = fk(q0)
    rel = _six(rel)
    return p0 + _mv(R0, rel[..., :3]), R0 @ _exp(rel[..., 3:])


def rotation_deg(Ra, Rb):
    """Geodesic distance between rotations in degrees."""
    R = _T(np.asarray(Ra, dtype=float)) @ np.asarray(Rb, dtype=float)
    return np.rad2deg(np.linalg.norm(_log(R), axis=-1))


def check(q0, q1):
    """Raise on disagreement with the legacy evaluator or a failed round trip."""
    q0, q1 = _six(q0), _six(q1)
    p, R = compose(q0, relative(q0, q1))
    p1, R1 = fk(q1)
    def mx(x):
        return float(np.max(np.abs(x)))
    errors = dict(roundtrip_mm=mx(np.linalg.norm(p-p1, axis=-1)),
                  roundtrip_deg=mx(rotation_deg(R, R1)),
                  orthogonal=mx(_T(R) @ R - np.eye(3)),
                  determinant=mx(np.linalg.det(R)-1))
    for q in (q0, q1):
        pos, rot = fk(q)
        origin = ev.pose_mm(q, (0., 0., 0.))
        basis = np.stack([ev.pose_mm(q, v)-origin for v in np.eye(3)], axis=-1)
        errors['legacy_mm'] = max(errors.get('legacy_mm', 0.), mx(pos-ev.pose_mm(q)))
        errors['legacy_basis'] = max(errors.get('legacy_basis', 0.), mx(rot-basis))
    if not all(np.isfinite(e) and e < 1e-7 for e in errors.values()):
        raise ValueError(f"Invalid EEF geometry: {errors}")
    return errors
