"""Offline-only single-axis observation for a small, fully visible wrist face."""
import cv2
import numpy as np


def find_face(image, tips):
    left, right = tips
    if left is None or right is None or abs(left[1] - right[1]) > 25:
        return None
    jaw = np.mean([left, right], axis=0)
    span = right[0] - left[0]
    if span <= 0:
        return None
    x0, y0 = np.maximum(0, np.floor(jaw - [span, 85]).astype(int))
    x1, y1 = np.minimum(image.shape[:2][::-1], np.ceil(jaw + [span, 85]).astype(int))
    roi = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    lab = cv2.cvtColor(cv2.GaussianBlur(roi, (3, 3), 0), cv2.COLOR_BGR2LAB)
    wood = cv2.inRange(lab, (42, 122, 130), (216, 144, 151))
    candidates = []
    contours = []
    for low, high in ((15, 45), (22, 66), (30, 90)):
        edges = cv2.morphologyEx(cv2.Canny(gray, low, high), cv2.MORPH_CLOSE, kernel)
        contours.extend(cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0])
    for contour in contours:
        quad = cv2.approxPolyDP(contour, .03 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        points = quad[:, 0].astype(float)
        if (points.min(0) < 2).any() or (points.max(0) >= np.array(gray.shape[::-1]) - 2).any():
            continue
        sides = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(sides, axis=1)
        if lengths.min() < 44 or lengths.max() >= 70 or lengths.min() < .78 * lengths.max():
            continue
        unit = sides / lengths[:, None]
        if np.max(np.abs(np.sum(unit * np.roll(unit, 1, axis=0), axis=1))) > .27:
            continue
        center = points.mean(0)
        # Test the material inside the measured outline, away from its mixed edge pixels.
        inside = np.zeros_like(gray)
        cv2.fillConvexPoly(inside, np.rint(center + .72 * (points - center)).astype(np.int32), 255)
        if np.mean(wood[inside > 0] > 0) < .93:
            continue
        center += [x0, y0]
        # Analyze only the visible gap. Reject competing faces instead of picking the nearest.
        if not left[0] < center[0] < right[0] or abs(center[1] - jaw[1]) > lengths.mean():
            continue
        candidates.append((center, float(np.ptp(points[:, 0])), points + [x0, y0]))
    if not candidates:
        return None
    centers = np.array([item[0] for item in candidates])
    if np.max(np.linalg.norm(centers - centers[0], axis=1)) > 5:
        return None
    return min(candidates, key=lambda item: np.linalg.norm(item[0] - np.median(centers, axis=0)))


class SmallFaceTrack:
    """Bridge at most three frames, requiring a current match and four current edges."""
    def __init__(self):
        self.reference = None
        self.time = 0

    def observe(self, stamp, frame, tips):
        if not 0 < stamp - self.time <= 70_000_000:
            self.reference = None
        self.time = stamp
        found = find_face(frame, tips)
        if found is not None:
            center, width, points = found
            radius = int(np.ceil(width*.62))
            u, v = np.rint(center).astype(int)
            patch = frame[v-radius:v+radius+1, u-radius:u+radius+1].copy()
            self.reference = stamp, found, patch, u-radius, v-radius
            return found
        if self.reference is None or any(tip is None for tip in tips):
            return None
        when, (center, width, points), patch, x, y = self.reference
        if stamp - when > 105_000_000 or abs(tips[0][1]-tips[1][1]) > 25:
            return None
        h, w = patch.shape[:2]
        margin = 8
        if min(x,y)<margin or y+h+margin>frame.shape[0] or x+w+margin>frame.shape[1]:
            return None
        search = frame[y-margin:y+h+margin, x-margin:x+w+margin]
        scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, best = cv2.minMaxLoc(scores)
        shift = np.array(best) - margin
        if score < .92 or np.any(np.abs(shift) == margin):
            return None
        now = center + shift
        if not tips[0][0] < now[0] < tips[1][0] or abs(now[1]-np.mean(tips,axis=0)[1])>width:
            return None
        # Each edge has to be visible in this frame, including edges not used by the color mask.
        edges = cv2.Canny(cv2.cvtColor(search,cv2.COLOR_BGR2GRAY),15,45)
        distances = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
        local = points + shift - [x-margin, y-margin]
        for a,b in zip(local,np.roll(local,-1,axis=0)):
            samples = np.rint(a + np.linspace(.12,.88,16)[:,None]*(b-a)).astype(int)
            if np.mean(distances[samples[:,1],samples[:,0]] <= 2.4) < .80:
                return None
        return now, width, points + shift
