"""Causal B3 release head, shared by fitting and offline prediction."""
import numpy as np


class Progress:
    """Summarize exposure of the drawer interior and relative tool movement."""
    def __init__(self, centroids, axis):
        self.centroids = np.asarray(centroids, dtype=float)
        self.axis = np.asarray(axis, dtype=float)
        self.mass = self.velocity = self.slow = self.raw = 0.
        self.position = self.origin = self.stamp = None

    def observe(self, rgb, xyz, stamp):
        from b3_retry15.grasp import visual, distances
        d0, d1 = distances(visual(rgb), self.centroids)
        exposed = float(d0 / (d0 + d1))
        x = float(xyz[:2] @ self.axis)
        if self.origin is None:
            self.position = self.origin = x
        # Nominal camera ticks, in timestamp order. A missing observation is
        # not counted as additional visible evidence.
        dt = 1. if self.stamp is None else (stamp - self.stamp) * 3.e-8
        self.velocity = .8*self.velocity + .2*(x - self.position)/dt
        self.slow = .75*self.slow + .25*exposed
        self.stamp, self.position = stamp, x
        self.mass += self.slow**2
        return np.array([1., (x-self.origin)/100., self.mass/30.,
                         self.velocity/3., self.slow])

    def predict(self, sample, coef, intents, raw):
        # The current E03 class and its full, already predicted chunk each
        # contribute one vote. No lookahead to the next camera observation.
        vote = float(raw in ('RELEASE','OPEN'))
        block = np.mean([v in ('RELEASE','OPEN') for v in intents])
        self.raw += .25*(.5*(block + vote) - self.raw)
        late = np.exp(-np.logaddexp(0., -float(sample @ coef)))
        # Continuous blend, retaining E03 on failed pulls with no visual change.
        trust = -np.expm1(-self.mass/8.)
        return float((1.-trust)*self.raw + trust*late)
