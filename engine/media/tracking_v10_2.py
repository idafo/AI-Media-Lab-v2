"""V10.2 policies. Observation slots are always local to a row."""
import numpy as np
from engine.media.tracking_v10_1 import ActiveTracker, hard_cut


class AdaptiveTracker(ActiveTracker):
    def step(self, frame, index, cut=False):
        row = super().step(frame, index, cut)
        if cut or not len(self.ids) or not self.since_reset:
            return row
        count = int(self.visible.sum())
        # Preserve recurrent state for transient drops. Refill after a
        # sustained collapse, or defer a scheduled reset for one frame.
        low = count < self.budget * .35
        previous_low = getattr(self, '_low', False) and self.since_reset > 1
        self._low = low
        if low and previous_low and self.since_reset >= 2:
            self._pending = (frame, index, self.visible.copy())
        elif hasattr(self, '_pending') and count >= self.budget * .75 and self.since_reset == self.interval:
            del self._pending
        return row


def guarded_frames(stream, metrics):
    """Suppress both edges only for isolated brightness spikes with a close return."""
    it = iter(stream)
    current = next(it, None)
    previous = None
    returning = False
    while current is not None:
        following = next(it, None)
        i, bgr = current
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        edge = metrics(previous, rgb) if previous is not None else None
        cut = edge is not None and hard_cut(edge) and not returning
        flash = False
        if cut and following is not None:
            after = np.ascontiguousarray(following[1][..., ::-1])
            delta = rgb.mean() - previous.mean()
            if abs(delta) >= 45 and delta * (rgb.mean() - after.mean()) > 0 and hard_cut(metrics(rgb, after)):
                bridge = metrics(previous, after)
                flash = bridge['gray_correlation'] >= .92 and bridge['mean_abs_diff'] <= 12
        yield i, bgr, edge if cut and not flash else None, flash
        previous, current, returning = rgb, following, flash


def combine(xy, score, accepted, reverse, geo, radius):
    """Forward evidence has priority. Never duplicate a match or resolve conflicting estimates by averaging."""
    other, confidence, valid = reverse
    both = valid & accepted
    conflict = both & (geo.distance(xy, other) > radius)
    additions = valid & ~accepted
    for j in np.flatnonzero(additions):
        if np.any(geo.distance(xy[accepted], other[j]) < radius):
            additions[j] = False
    accepted[conflict] = False
    xy[additions] = other[additions]
    score[additions] = confidence[additions]
    accepted[additions] = True
    return additions, conflict


def gaps(scene, verified, offset=0):
    starts = np.r_[True, scene[1:] != scene[:-1]]
    missing = ~starts & ~verified.any(axis=1)
    edges = np.diff(np.r_[0, missing, 0])
    runs = [[int(a+offset), int(b-1+offset)] for a,b in
            zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
    return dict(scene_starts=int(starts.sum()), within_scene_frames=int((~starts).sum()),
                zero_verified_inside_scene=int(missing.sum()), zero_runs_inclusive=runs)
