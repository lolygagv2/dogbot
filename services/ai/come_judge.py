#!/usr/bin/env python3
"""
services/ai/come_judge.py - "come" judged by approach, not by pose (2026-12-27).

Pass if, after the cue, the dog's box clearly grows, or the dog goes from far
or out of view to close. Any pose counts. Growing and then vanishing (too
close for the detector) is a pass. A dog already close before the cue cannot
show an approach: Coach then picks another trick.

Fed about 5 times a second with the dog's box (fractions of the frame) or
"no dog". Size = box area (width x height as fractions of the frame).

  baseline   median size in the first second from the start of the cue (and
             the second before it, when known). No dog there at all = out of
             view.
  close      box height >= 0.70 of the frame, or size >= 0.35.
  grew       size >= 1.6 x baseline AND >= baseline + 0.08, on 2 pictures in
             a row.
  arrived    baseline out of view or far (size < 0.20), now close on 2
             pictures in a row.
  vanished   the last box seen was bigger than the baseline (>= 1.3 x and
             >= + 0.05) and then no dog for 0.6 s.

"Out of view" is not trusted when the dog was last seen close within the 10 s
before the cue: a dog against the lens is not found by the detector either.

Pure logic: no camera, no model. Setting `come_judge` = approach (default) |
pose (the old way: stand or sit held), read at each cue.
"""
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

SETTING_KEY = 'come_judge'
MODES = ('approach', 'pose')
DEFAULT_MODE = 'approach'

SAMPLE_INTERVAL_S = 0.18          # about 5 a second
BASELINE_S = 1.0                  # from the start of the cue
PRE_CUE_S = 1.0                   # history used with it
CLOSE_H = 0.70
CLOSE_AREA = 0.35
FAR_AREA = 0.20
GROW_RATIO = 1.6
GROW_ADD = 0.08
VANISH_RATIO = 1.3
VANISH_ADD = 0.05
VANISH_S = 0.6
RECENT_CLOSE_S = 10.0
MIN_DET_CONF = 0.25
HISTORY_S = 15.0


def is_close(h: float, area: float) -> bool:
    return h >= CLOSE_H or area >= CLOSE_AREA


def judge(samples: List[Tuple[float, Optional[float], Optional[float]]], t_cue: float, t_watch: float,
          now: Optional[float] = None, recently_close: bool = False) -> Dict[str, Any]:
    """samples: (time, box height, box area) oldest first; height / area None
    = no dog in that picture. Only what happened from t_watch on can pass.
    -> {'passed', 'why', 'at_s', 'baseline', 'already_close', 'confidence'}."""
    base = [s for s in samples if t_cue - PRE_CUE_S <= s[0] <= t_cue + BASELINE_S]
    seen = sorted(s[2] for s in base if s[2] is not None)
    seen_h = sorted(s[1] for s in base if s[1] is not None)
    out_of_view = not seen
    baseline = seen[len(seen) // 2] if seen else 0.0
    base_h = seen_h[len(seen_h) // 2] if seen_h else 0.0
    already_close = (not out_of_view and is_close(base_h, baseline)) or (out_of_view and recently_close)
    out = {'passed': False, 'why': None, 'at_s': None, 'baseline': round(baseline, 3),
           'baseline_out_of_view': out_of_view, 'already_close': already_close, 'confidence': 0.0}
    if already_close:
        out['why'] = 'already_close'
        return out
    watched = [s for s in samples if s[0] >= t_watch]
    grow_at = max(baseline * GROW_RATIO, baseline + GROW_ADD)
    far = out_of_view or baseline < FAR_AREA
    run_grow = run_close = 0
    last_seen: Optional[Tuple[float, float, float]] = None
    for t, h, a in watched:
        if a is None:
            run_grow = run_close = 0
            if (last_seen is not None and not out_of_view
                    and last_seen[2] >= max(baseline * VANISH_RATIO, baseline + VANISH_ADD)
                    and t - last_seen[0] >= VANISH_S):
                return {**out, 'passed': True, 'why': 'grew_then_vanished', 'at_s': round(t - t_watch, 2),
                        'confidence': 0.8}
            continue
        last_seen = (t, h, a)
        run_grow = run_grow + 1 if (not out_of_view and a >= grow_at) else 0
        run_close = run_close + 1 if (far and is_close(h, a)) else 0
        if run_close >= 2:
            return {**out, 'passed': True, 'why': 'out_of_view_to_close' if out_of_view else 'far_to_close',
                    'at_s': round(t - t_watch, 2), 'confidence': 0.9}
        if run_grow >= 2:
            return {**out, 'passed': True, 'why': 'grew', 'at_s': round(t - t_watch, 2),
                    'confidence': round(min(0.95, 0.7 + 0.25 * min(1.0, (a - baseline) / 0.3)), 2)}
    return out


class ComeJudge:
    """Keeps the last seconds of box sizes while Coach runs."""

    def __init__(self):
        self._lock = threading.Lock()
        self._hist: deque = deque()             # (t, h or None, area or None)
        self._last = 0.0
        self._t_cue: Optional[float] = None
        self._t_watch: Optional[float] = None
        self._recent_close = False

    def feed(self, dogs, ai_size: Tuple[int, int], now: Optional[float] = None) -> None:
        """Detection-loop hook (Coach only). The surest box, or no dog."""
        now = now if now is not None else time.time()
        if now - self._last < SAMPLE_INTERVAL_S:
            return
        self._last = now
        h_px, w_px = ai_size
        best = None
        for d in dogs or []:
            try:
                if float(d.confidence) >= MIN_DET_CONF and (best is None or d.confidence > best.confidence):
                    best = d
            except Exception:
                continue
        if best is None:
            item = (now, None, None)
        else:
            w = min(1.0, max(0.0, (best.x2 - best.x1) / float(w_px)))
            h = min(1.0, max(0.0, (best.y2 - best.y1) / float(h_px)))
            item = (now, h, w * h)
        with self._lock:
            self._hist.append(item)
            while self._hist and now - self._hist[0][0] > HISTORY_S:
                self._hist.popleft()

    def close_now(self, now: Optional[float] = None) -> bool:
        """Is the dog already close (or was it last seen close and has since
        vanished)? Then "come" cannot be shown: pick another trick."""
        now = now if now is not None else time.time()
        with self._lock:
            recent = [s for s in self._hist if now - s[0] <= RECENT_CLOSE_S]
        seen = [s for s in recent if s[2] is not None]
        if not seen:
            return False
        last = seen[-1]
        if now - last[0] <= 1.0:
            lately = [s for s in seen if now - s[0] <= 1.0]
            hs, areas = sorted(s[1] for s in lately), sorted(s[2] for s in lately)
            return is_close(hs[len(hs) // 2], areas[len(areas) // 2])
        return is_close(last[1], last[2])           # gone now, but it left while close

    def begin(self, now: Optional[float] = None) -> None:
        """The cue starts now."""
        now = now if now is not None else time.time()
        with self._lock:
            before = [s for s in self._hist if s[2] is not None and now - RECENT_CLOSE_S <= s[0] < now - PRE_CUE_S]
            self._recent_close = bool(before) and is_close(before[-1][1], before[-1][2])
            self._t_cue, self._t_watch = now, None

    def watching(self, now: Optional[float] = None) -> None:
        self._t_watch = now if now is not None else time.time()

    def verdict(self, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if self._t_cue is None or self._t_watch is None:
            return None
        with self._lock:
            samples = list(self._hist)
        return judge(samples, self._t_cue, self._t_watch, now, self._recent_close)

    def end(self) -> None:
        self._t_cue = self._t_watch = None


def read_mode() -> str:
    try:
        from core.store import get_store
        val = get_store().get_setting(SETTING_KEY)
    except Exception:
        val = None
    return val if val in MODES else DEFAULT_MODE


def write_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    from core.store import get_store
    get_store().set_setting(SETTING_KEY, mode)
    return mode


_instance: Optional[ComeJudge] = None


def get_come_judge() -> ComeJudge:
    global _instance
    if _instance is None:
        _instance = ComeJudge()
    return _instance


def feed_frame(dogs, ai_size, now=None) -> None:
    j = _instance
    if j is not None:
        j.feed(dogs, ai_size, now)


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == 'mode':
        print(f"{SETTING_KEY} = {write_mode(sys.argv[2])}")
    else:
        print(f"{SETTING_KEY} = {read_mode()}   (set with: python -m services.ai.come_judge mode approach|pose)")
