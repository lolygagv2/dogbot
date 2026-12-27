#!/usr/bin/env python3
"""
services/ai/turn_tracker.py - "spin" judged as movement over time (2026-12-27).

The per-frame classifiers label a still pose (sit / stand / lie); their spin
rules only catch a blur-fast spin inside about one second. A dog asked to spin
turns once, slowly, and stops: 0 of 23 spin cues were recognised.

This tracker follows the dog's body axis (shoulders -> rump) across frames:

    side-on one way  ->  side-on the other way  ->  side-on the first way again

inside TURN_WINDOW_S is one full turn. Between the side-on phases the dog
faces the camera or faces away; when both in-between phases could be read and
they are the same (toward the camera twice), the dog turned and came back, and
that is not a spin. ONE full turn is a success; nothing has to be continuous.

Pure geometry on keypoints the pose model already produced: no model, no
inference, a few float operations per frame.
"""
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from services.ai import dog_keypoints as _kp

TURN_WINDOW_S = 4.0        # one full turn must fit in this
SIDE_MIN_FRAC = 0.18       # |front.x - back.x| / box width to count as side-on
KP_MIN_CONF = 0.30
FACE_VISIBLE_CONF = 0.50   # mean nose/chin confidence above this: facing the camera
FORGET_S = 6.0

# dogpose_14 keypoint order: services/ai/dog_keypoints.py
# Body axis = front of the body -> tail base (12). The withers (22) were the
# intended front point, but dogpose_14 never outputs them (see NEVER_SEEN in
# dog_keypoints.py), so the tops of the front legs (2, 8) stand in, and the
# tops of the rear legs (5, 11) when the tail base is hidden. The head is not
# used: a head that turns must not look like a body that turns.
FRONT_KPS = (_kp.WITHERS,) + _kp.FRONT_ELBOWS
BACK_KPS = (_kp.TAIL_START,)
BACK_FALLBACK_KPS = _kp.REAR_ELBOWS
FACE_KPS = _kp.FACE


def _mean_x(kpts: np.ndarray, idxs) -> Optional[float]:
    xs = [float(kpts[i, 0]) for i in idxs if i < len(kpts) and kpts[i, 2] >= KP_MIN_CONF]
    return sum(xs) / len(xs) if xs else None


def body_axis(kpts: np.ndarray, bbox) -> Optional[float]:
    """Front-of-body minus tail-base x offset as a fraction of the box
    width, or None when either end cannot be seen."""
    if kpts is None or len(kpts) < 24 or kpts.shape[1] < 3:
        return None
    front, back = _mean_x(kpts, FRONT_KPS), _mean_x(kpts, BACK_KPS)
    if back is None:
        back = _mean_x(kpts, BACK_FALLBACK_KPS)
    if front is None or back is None:
        return None
    width = max(float(bbox[2]) - float(bbox[0]), 1.0)
    return (front - back) / width


def face_visible(kpts: np.ndarray) -> bool:
    confs = [float(kpts[i, 2]) for i in FACE_KPS if i < len(kpts)]
    return bool(confs) and sum(confs) / len(confs) >= FACE_VISIBLE_CONF


class TurnTracker:
    def __init__(self):
        self._lock = threading.Lock()
        # dog_id -> {'phases': [(side, t)], 'between': [facing or None], 'mid': (|dx|, facing) or None, 'seen': t}
        self._dogs: Dict[str, Dict] = {}
        self._n_frames = 0          # frames fed since the last take_counts()
        self._n_axis = 0            # ... of which the body axis could be measured

    def take_counts(self) -> Tuple[int, int]:
        """(frames fed, frames with a measurable body axis) since the last
        call. For the detector's 5 s status line: the real rate the tracker gets."""
        with self._lock:
            out = (self._n_frames, self._n_axis)
            self._n_frames = self._n_axis = 0
        return out

    def reset(self, dog_id: Optional[str] = None) -> None:
        with self._lock:
            if dog_id is None:
                self._dogs.clear()
            else:
                self._dogs.pop(dog_id, None)

    def update(self, dog_id: str, keypoints, bbox, t: float) -> Tuple[bool, float]:
        """Feed one frame. -> (full turn just completed, confidence)."""
        try:
            kpts = np.asarray(keypoints, dtype=float)
            dx = body_axis(kpts, bbox)
        except Exception:
            return False, 0.0
        with self._lock:
            st = self._dogs.get(dog_id)
            if st is None or t - st['seen'] > FORGET_S:
                st = self._dogs[dog_id] = {'phases': [], 'between': [], 'mid': None, 'seen': t}
            st['seen'] = t
            self._n_frames += 1
            if dx is None:
                return False, 0.0
            self._n_axis += 1
            phases: List[Tuple[int, float]] = st['phases']
            if abs(dx) < SIDE_MIN_FRAC:
                # between two side-on phases: remember the most end-on frame
                if phases and (st['mid'] is None or abs(dx) < st['mid'][0]):
                    st['mid'] = (abs(dx), 'front' if face_visible(kpts) else 'back')
                return False, 0.0
            side = 1 if dx > 0 else -1
            if phases and phases[-1][0] == side:
                phases[-1] = (side, phases[-1][1])       # still the same side
                st['mid'] = None                           # went end-on and came back the same way
                return False, 0.0
            if phases:
                st['between'].append(st['mid'][1] if st['mid'] else None)
            phases.append((side, t))
            st['mid'] = None
            # keep the last three side-on phases
            while len(phases) > 3:
                phases.pop(0)
                st['between'].pop(0)
            if len(phases) < 3:
                return False, 0.0
            if t - phases[0][1] > TURN_WINDOW_S:
                phases.pop(0)
                st['between'].pop(0)
                return False, 0.0
            a, b = st['between'][0], st['between'][1]
            if a is not None and a == b:
                # same end-on view twice: turned and came back, not a full turn
                phases.pop(0)
                st['between'].pop(0)
                return False, 0.0
            conf = 0.90 if (a is not None and b is not None) else 0.80
            # the side the dog ended on is where its next turn starts
            st['phases'] = [(side, t)]
            st['between'] = []
            st['mid'] = None
            return True, conf
