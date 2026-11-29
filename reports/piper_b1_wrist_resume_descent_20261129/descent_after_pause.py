"""Causal post-pause descent evidence, applied only to supplemental wrist detections."""
from collections import deque
from statistics import median


class DescentAfterPause:
    """A retained stationary reference, with per-frame measured evidence after it."""

    def __init__(self,settings):
        self.settings=settings
        self.history=deque(maxlen=settings["pause_frames"])
        self.anchor=None
        self.last_ns=None

    def reset(self):
        self.history.clear()
        self.anchor=None

    def step(self,row,absolute_height_ok):
        now=row["stamp"]
        if self.last_ns is not None and not 0<now-self.last_ns<=50_000_000:
            self.reset()
        self.last_ns=now
        obs=row["optical"]
        underlying=bool(row["new_over"] and absolute_height_ok and (row["wrist"] or row["supplement"]))
        if not underlying:
            self.reset()
            return None
        if self.anchor is not None and now-self.anchor["stamp"]>self.settings["max_age_ns"]:
            self.anchor=None
        if not row["supplement"] or obs is None:
            # Direct wrist frames still count through the stock branch. The
            # geometric anchor may survive one direct frame but cannot be updated here.
            self.history.clear()
            return None
        z=float(row["z_mm"])
        edge=float(obs["normalized_offset"])
        width=float(obs["wood_width_px"])
        center=float(obs["wood_center_x_px"])
        self.history.append((z,edge,width,center))
        if len(self.history)==self.history.maxlen:
            zs,edges,widths,centers=zip(*self.history)
            if (max(zs)-min(zs)<=self.settings["pause_z_span_mm"]
                and max(edges)-min(edges)<=self.settings["pause_edge_span"]
                and max(centers)-min(centers)<=.25*median(widths)
                and min(widths)>=.8*max(widths)):
                self.anchor=dict(frame=row["frame"],stamp=now,z=median(zs),edge=median(edges),
                                 center=median(centers),width=median(widths))
        if self.anchor is None:
            return None
        a=self.anchor
        compatible=(abs(center-a["center"])<=.25*a["width"] and
                    .80<=width/a["width"]<=1.25)
        if not compatible:
            self.reset()
            return None
        dz=a["z"]-z
        dy=edge-a["edge"]
        return dict(anchor_frame=a["frame"],anchor_z_mm=a["z"],anchor_edge=a["edge"],z_descent_mm=dz,
                    edge_change=dy,anchor_age_ms=(now-a["stamp"])/1e6,
                    allow=dz>=self.settings["min_descent_mm"] and dy>=self.settings["min_edge_change"])
