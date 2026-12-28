#!/usr/bin/env python3
"""
services/ai/spin_facing.py - "spin" judged from the way the dog's body faces,
COACH SPIN CUES ONLY (2026-12-27).

Model: /data/models/pose_v4_spin/pose_v4_spin_h8.hef (spec.json next to it).
It has two outputs; ONLY the facing output (sin, cos) is used here. Sit and
lie down keep coming from pose_v4_h8.hef (services/ai/pose_v2.py), and
dogpose_14 and every other model are untouched.

Rule: services/ai/spin_rule.py (SpinRule3, copied unchanged from the model
folder; described in SPIN_RULE.txt), with the numbers of spec.json.

What it does: during a spin cue the camera hands over every frame (the spin
clip recorder's hook, services/perception/spin_clip.py). About 15 times a
second a worker cuts the dog out with the detector's last box (made 1.3 times
wider, because the box is from an earlier frame; a box older than 0.5 s is not
used), letterboxes it to 224 as for pose_v4, asks the chip for the facing and
feeds the rule. The chip is shared with the detector under its lock.

Setting `spin_mode` (robot settings table), read at the start of each cue:
  live      the rule decides spin: pass as soon as it passes while the answer
            is being watched for. The notes keep what the old rule
            (services/ai/turn_tracker.py) would have said.
  practice  (default) the old rule decides; this only writes notes.
  off       nothing runs.
Change it with:  env_new/bin/python -m services.ai.spin_facing mode live|practice|off

Notes, in the spin clip's own folder (/data/spin_clips/<clip>/):
  facing.csv   one row per picture: time, facing, box, degrees turned, passes
  spin.json    the cue: who decided, every pass, the old rule's answer,
               pictures per second
and one summary line per cue in /data/spin_clips/spin_cues.jsonl.

Replay: replay_clip() runs a saved clip through the same code and the real
chip, at the clip's own speed, with the detector running beside it.
"""
import csv
import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from services.ai.spin_rule import SpinRule3

logger = logging.getLogger('SpinFacing')

MODEL = Path('/data/models/pose_v4_spin/pose_v4_spin_h8.hef')
FACING_OUTPUT = 'conv25'                         # pose_v4_spin/conv25 = (sin, cos)
NOTES_ROOT = Path('/data/spin_clips')
SETTING_KEY = 'spin_mode'
MODES = ('off', 'practice', 'live')
DEFAULT_MODE = 'practice'

# spec.json "spin_rule.numbers" / the call given in SPIN_RULE.txt
RULE_NUMBERS = dict(T=1.5, min_len=0.3, tau=0.1, side_n=2, side_cone=30.0, need=180.0, max_gap=0.7,
                    max_box_age=0.5, close_side=0.65, close_area=0.30, quiet=1.5)
MAX_BOX_AGE_S = RULE_NUMBERS['max_box_age']
CLOSE_SIDE, CLOSE_AREA = RULE_NUMBERS['close_side'], RULE_NUMBERS['close_area']
MIN_LEN = RULE_NUMBERS['min_len']
WIDEN = 1.3                                      # a box from an earlier frame: this much wider
MARGIN = 0.15                                    # spec.json crop margin, each side
CROP_LONG_EDGE = 512                             # spec.json max_long_side_before_letterbox
MIN_INTERVAL_S = 0.055                           # every 2nd camera frame = 15 pictures a second
MIN_DET_CONF = 0.25
MAX_CUE_S = 60.0
PASS_CONFIDENCE = {'turn': 0.90, 'sides': 0.80}  # reported with a pass (the rule gives no score)

FACING_NAMES = ('front', 'front-left', 'left', 'back-left', 'back', 'back-right', 'right', 'front-right')
CSV_HEADER = ['picture', 'time_utc', 'seconds_from_cue', 'phase', 'sensor_timestamp_ns', 'status',
              'sin', 'cos', 'angle_deg', 'length', 'facing', 'box_x', 'box_y', 'box_w', 'box_h',
              'box_age_s', 'own_box', 'dogs_in_view', 'turned_deg', 'event', 'infer_ms']


def facing_name(angle_deg: float) -> str:
    return FACING_NAMES[int(((angle_deg % 360.0) + 22.5) // 45) % 8]


def crop_input(frame_bgr: np.ndarray, box: Dict[str, float], widen: bool) -> Optional[np.ndarray]:
    """The model's input for this box (fractions of the frame): box (1.3 times
    wider about its centre when it is not this picture's own), 15 % margin on
    each side, clipped, long edge at most 512, letterboxed to 224 x 224 RGB."""
    import cv2
    from services.ai.pose_v2 import letterbox_rgb
    h, w = frame_bgr.shape[:2]
    bw = box['w'] * (WIDEN if widen else 1.0)
    cx = box['x'] + box['w'] / 2.0
    x1, x2 = (cx - bw / 2.0 - MARGIN * bw) * w, (cx + bw / 2.0 + MARGIN * bw) * w
    y1, y2 = (box['y'] - MARGIN * box['h']) * h, (box['y'] + box['h'] + MARGIN * box['h']) * h
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    scale = CROP_LONG_EDGE / float(max(crop.shape[:2]))
    if scale < 1.0:
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    return letterbox_rgb(np.ascontiguousarray(crop[:, :, ::-1]))


def turned_degrees(rule: SpinRule3) -> float:
    """How far the rule's followed total has moved one way inside its window
    (the number it compares with 180)."""
    if not rule.hist or rule.total is None:
        return 0.0
    lo = min(h[1] for h in rule.hist)
    hi = max(h[1] for h in rule.hist)
    return rule.total - lo if rule.total - lo >= hi - rule.total else rule.total - hi


# ------------------------------------------------------------------ the chip

class _FacingChip:
    """pose_v4_spin as one more network group on the AI controller's VDevice,
    used between the detector's own inferences under the controller's chip
    lock (same way as the posture classifier)."""

    def __init__(self, ai):
        self._ai = ai
        self._vdev = None
        self._ng = None
        self.error: Optional[str] = None

    def _configure(self) -> None:
        import hailo_platform as hpf
        hef = hpf.HEF(str(MODEL))
        params = hpf.ConfigureParams.create_from_hef(hef=hef, interface=hpf.HailoStreamInterface.PCIe)
        ng = self._ai.vdevice.configure(hef, params)[0]
        self._hef, self._ng = hef, ng
        self._ng_params = ng.create_params()
        self._in_params = hpf.InputVStreamParams.make_from_network_group(
            ng, quantized=True, format_type=hpf.FormatType.UINT8)
        self._out_params = hpf.OutputVStreamParams.make_from_network_group(
            ng, quantized=False, format_type=hpf.FormatType.FLOAT32)   # HailoRT dequantizes
        self._in_name = hef.get_input_vstream_infos()[0].name
        names = [i.name for i in hef.get_output_vstream_infos()]
        self._out_name = next(n for n in names if n.endswith(FACING_OUTPUT))
        self._vdev = self._ai.vdevice
        logger.info(f"[SPIN] model loaded on the chip: {MODEL.name}, facing output {self._out_name}")

    def release(self) -> None:
        """Called (under the chip lock) before the controller releases the VDevice."""
        self._ng = None
        self._vdev = None

    def infer(self, x224: np.ndarray) -> Optional[Tuple[float, float]]:
        """224x224x3 uint8 RGB -> (sin, cos), or None."""
        import hailo_platform as hpf
        ai = self._ai
        with ai.chip_lock:
            if not getattr(ai, 'model_loaded', False) or ai.vdevice is None:
                return None                              # asleep / unloaded
            try:
                if self._ng is None or self._vdev is not ai.vdevice:
                    self._configure()
                with self._ng.activate(self._ng_params):
                    with hpf.InferVStreams(self._ng, self._in_params, self._out_params) as pipe:
                        out = pipe.infer({self._in_name: x224[None].astype(np.uint8)})
                self.error = None
                v = np.asarray(out[self._out_name], dtype=np.float32).reshape(-1)
                return float(v[0]), float(v[1])
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                self._ng = None
                self._vdev = None
                logger.warning(f"[SPIN] inference failed: {self.error}")
                return None


# ------------------------------------------------------------------ service

class SpinFacing:
    def __init__(self, infer_fn: Optional[Callable[[np.ndarray], Optional[Tuple[float, float]]]] = None,
                 mode_fn: Optional[Callable[[], str]] = None, threaded: bool = True,
                 notes_root: Optional[Path] = None, min_interval_s: float = MIN_INTERVAL_S):
        self._infer = infer_fn
        self._mode_fn = mode_fn or read_mode
        self._threaded = threaded
        self._notes_root = Path(notes_root) if notes_root else NOTES_ROOT
        self._min_interval = min_interval_s
        self._lock = threading.Lock()
        self._cue: Optional[Dict[str, Any]] = None
        self._slot = None                                 # the newest picture waiting for the worker
        self._wake = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._busy = False
        self._chip: Optional[_FacingChip] = None

    # ---- wiring ---------------------------------------------------------

    def attach(self, ai) -> bool:
        """Use the AI controller's chip. False when the model file is missing."""
        if not MODEL.is_file():
            logger.warning(f"[SPIN] {MODEL} not found - spin facing off")
            return False
        self._chip = _FacingChip(ai)
        self._infer = self._chip.infer
        try:
            ai.aux_release_hooks.append(self._chip.release)
        except Exception:
            pass
        logger.info(f"[SPIN] attached, mode = {self._mode_fn()}")
        return True

    def available(self) -> bool:
        return self._infer is not None

    @property
    def active(self) -> bool:
        return self._cue is not None

    def _ensure_worker(self) -> None:
        if self._threaded and (self._thread is None or not self._thread.is_alive()):
            self._thread = threading.Thread(target=self._run, daemon=True, name='SpinFacing')
            self._thread.start()

    # ---- cue life -------------------------------------------------------

    def begin_cue(self, dog_id: Optional[str], dog_name: Optional[str], attempt: int,
                  clip_dir: Optional[Path] = None, now: Optional[float] = None) -> Optional[str]:
        """Coach is about to speak a spin cue. Returns the mode in force, or None."""
        self.end_cue('abandoned')
        mode = self._mode_fn()
        if mode == 'off' or not self.available():
            return None
        now = now if now is not None else time.time()
        cue = {'mode': mode, 'dog_id': dog_id, 'dog_name': dog_name, 'attempt': int(attempt or 1),
               't_cue': now, 't_watch': None, 'dir': Path(clip_dir) if clip_dir else None,
               'rule': SpinRule3(**RULE_NUMBERS), 'samples': [], 'passes': [], 'pass': None,
               'box': None, 'last_accept': -1e9, 'replaced': 0, 'no_answer': 0, 'answers': 0,
               'old_pass_at': None, 'old_pass_conf': None, 'old_seen': None, 'last': None}
        with self._lock:
            self._cue = cue
        self._ensure_worker()
        return mode

    def mark_watching(self, now: Optional[float] = None) -> None:
        """The cue has been spoken; the answer window starts now."""
        cue = self._cue
        if cue is not None and cue['t_watch'] is None:
            cue['t_watch'] = now if now is not None else time.time()

    # ---- detector side --------------------------------------------------

    def note_boxes(self, dogs, ai_size: Tuple[int, int], sensor_ts: Optional[int], frame_time: float) -> None:
        """Detection loop: what the detector found on the frame with this
        sensor timestamp, taken at this time."""
        if self._cue is None:
            return
        h_px, w_px = ai_size
        best, n = None, 0
        for d in dogs or []:
            try:
                if float(d.confidence) >= MIN_DET_CONF:
                    n += 1
                    if best is None or d.confidence > best.confidence:
                        best = d
            except Exception:
                continue
        box = None
        if best is not None:
            x, y = max(0.0, best.x1 / w_px), max(0.0, best.y1 / h_px)
            box = {'x': x, 'y': y, 'w': min(1.0 - x, (best.x2 - best.x1) / w_px),
                   'h': min(1.0 - y, (best.y2 - best.y1) / h_px), 'conf': float(best.confidence)}
        self.set_box(box, n, frame_time, sensor_ts)

    def set_box(self, box: Optional[Dict[str, float]], dogs: int, frame_time: float,
                sensor_ts: Optional[int] = None) -> None:
        """The newest detector answer. With no dog found the last box stays
        (and grows old); the number of dogs in view is always the newest."""
        cue = self._cue
        if cue is None:
            return
        with self._lock:
            old = cue['box']
            if box is not None:
                cue['box'] = {'box': box, 't': frame_time, 'ts': sensor_ts, 'dogs': dogs}
            elif old is not None:
                cue['box'] = {**old, 'dogs': dogs}

    # ---- camera side ----------------------------------------------------

    def offer(self, array, now: float, sensor_ts: Optional[int] = None, rotated: bool = False,
              rotate_code=None) -> None:
        """Camera thread, every frame while a spin clip is open. Keeps every
        2nd frame (15 a second) for the worker; never blocks."""
        cue = self._cue
        if cue is None or array is None:
            return
        if now - cue['t_cue'] > MAX_CUE_S:
            return
        if now - cue['last_accept'] < self._min_interval:
            return
        cue['last_accept'] = now
        item = (cue, array, now, sensor_ts, rotated, rotate_code)
        if not self._threaded:
            self._process(*item)
            return
        with self._wake:
            if self._slot is not None:
                cue['replaced'] += 1                     # the worker was still busy with an earlier picture
            self._slot = item
            self._wake.notify()

    def _run(self) -> None:
        while True:
            with self._wake:
                if self._slot is None:
                    self._wake.wait(timeout=5.0)
                item, self._slot = self._slot, None
                if item is None:
                    if self._cue is None:
                        return                           # idle: the next cue starts a new worker
                    continue
                self._busy = True
            try:
                self._process(*item)
            except Exception as e:
                logger.warning(f"[SPIN] picture skipped: {e}")
            finally:
                self._busy = False

    def wait_idle(self, timeout: float = 3.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self._slot is None and not self._busy:
                return True
            time.sleep(0.005)
        return False

    def _process(self, cue, array, now: float, sensor_ts, rotated: bool, rotate_code) -> None:
        if self._cue is not cue:
            return
        with self._lock:
            b = cue['box']
        t = sensor_ts / 1e9 if sensor_ts else now          # the rule's clock: the sensor's own when there is one
        t_watch = cue['t_watch']
        row = {'now': now, 'ts': sensor_ts, 'phase': 'watching' if t_watch is not None and now >= t_watch else 'cue_spoken',
               'status': 'ok', 'dogs': b['dogs'] if b else None}
        age = own = box = None
        if b is not None:
            box = b['box']
            age = (sensor_ts - b['ts']) / 1e9 if (sensor_ts and b['ts']) else now - b['t']
            own = abs(age) < 1e-4
            age = max(0.0, age)
            row.update(box=box, age=age, own=own)
        rule: SpinRule3 = cue['rule']
        sc = None
        if b is None:
            row['status'] = 'no_box'
        elif (b['dogs'] or 0) >= 2:
            row['status'] = 'two_dogs'
        elif max(box['w'], box['h']) >= CLOSE_SIDE or box['w'] * box['h'] >= CLOSE_AREA:
            row['status'] = 'too_close'
        elif age > MAX_BOX_AGE_S:
            row['status'] = 'old_box'
        else:
            if not rotated and rotate_code is not None:
                import cv2
                array = cv2.rotate(array, rotate_code)
            x = crop_input(array, box, widen=not own)
            t0 = time.perf_counter()
            sc = self._infer(x) if x is not None else None
            row['infer_ms'] = (time.perf_counter() - t0) * 1000.0
            if sc is None:
                row['status'] = 'no_answer'
                cue['no_answer'] += 1
        if sc is not None:
            cue['answers'] += 1
            length = math.hypot(sc[0], sc[1])
            angle = math.degrees(math.atan2(sc[0], sc[1])) % 360.0
            row.update(sin=sc[0], cos=sc[1], angle=angle, length=length)
            if length < MIN_LEN:
                row['status'] = 'unsure'
            out = rule.update(t, sc[0], sc[1], age, box['w'], box['h'], b['dogs'])
        else:
            out = rule.update(t, None, None, age, box['w'] if box else None, box['h'] if box else None,
                              b['dogs'] if b else None)
        row['turned'] = out[1] if out else turned_degrees(rule)
        if out:
            row['event'] = out[0]
            p = {'kind': out[0], 'degrees': round(float(out[1]), 1), 'at_s': round(now - cue['t_cue'], 3),
                 'at_watch_s': round(now - t_watch, 3) if t_watch is not None else None,
                 'phase': row['phase'], 't': now}
            cue['passes'].append(p)
            if row['phase'] == 'watching' and cue['pass'] is None:
                cue['pass'] = p
            logger.info(f"[SPIN] rule passed: {out[0]} {out[1]:.0f} degrees at {p['at_s']:.2f} s from the cue "
                        f"({row['phase']}, mode {cue['mode']})")
        with self._lock:
            if self._cue is cue:
                cue['samples'].append(row)
                cue['last'] = row

    # ---- verdicts -------------------------------------------------------

    def note_old_rule(self, completed: bool, behavior: Optional[str], confidence: Optional[float]) -> None:
        """What the old rule says right now (Coach calls this on every look,
        before a LIVE verdict replaces it)."""
        cue = self._cue
        if cue is None:
            return
        if behavior:
            cue['old_seen'] = behavior
        if completed and cue['old_pass_at'] is None:
            cue['old_pass_at'] = time.time()
            cue['old_pass_conf'] = confidence

    def live_verdict(self) -> Optional[Tuple[bool, float]]:
        """LIVE setting: (passed, confidence). None in every other case - the
        old rule decides (also when the chip gives no answers at all)."""
        cue = self._cue
        if cue is None or cue['mode'] != 'live':
            return None
        if cue['pass'] is not None:
            return True, PASS_CONFIDENCE.get(cue['pass']['kind'], 0.8)
        if cue['answers'] == 0 and cue['no_answer'] >= 10:
            return None                                  # the model is not answering: the old rule decides
        return False, 0.0

    def latest_text(self, max_age_s: float = 1.0) -> Optional[str]:
        """For the Coach video: 'spin live: left 92, turned +135' while a spin
        cue is open."""
        cue = self._cue
        if cue is None:
            return None
        head = f"spin {cue['mode']}"
        if cue['pass'] is not None:
            return f"{head}: PASS {cue['pass']['kind']} {abs(cue['pass']['degrees']):.0f} deg"
        r = cue['last']
        if not r or time.time() - r['now'] > max_age_s:
            return f"{head}: no picture"
        if 'angle' not in r:
            return f"{head}: {r['status'].replace('_', ' ')}"
        sure = '' if r['status'] != 'unsure' else ' (unsure)'
        return f"{head}: {facing_name(r['angle'])} {r['angle']:.0f} deg{sure}, turned {r['turned']:+.0f}"

    def end_cue(self, result: str, confidence: Optional[float] = None, behavior: Optional[str] = None,
                now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """The cue was judged (or dropped). Writes the notes; returns the summary."""
        with self._lock:
            cue, self._cue = self._cue, None
        with self._wake:
            self._slot = None
        if cue is None:
            return None
        now = now if now is not None else time.time()
        rows: List[Dict[str, Any]] = cue['samples']
        if not rows and result == 'abandoned':
            return None
        t_cue, t_watch = cue['t_cue'], cue['t_watch']
        span = rows[-1]['now'] - rows[0]['now'] if len(rows) > 1 else 0.0
        status: Dict[str, int] = {}
        for r in rows:
            status[r['status']] = status.get(r['status'], 0) + 1
        ms = sorted(r['infer_ms'] for r in rows if 'infer_ms' in r)
        answered = [r for r in rows if 'angle' in r]
        # pictures a second over the stretches where the chip was being asked
        # (gaps of more than 0.5 s without an answer are not counted)
        ans_t = [r['now'] for r in answered]
        run_s = sum(b - a for a, b in zip(ans_t, ans_t[1:]) if b - a <= 0.5)
        run_n = sum(1 for a, b in zip(ans_t, ans_t[1:]) if b - a <= 0.5)
        decided_by = 'spin_rule_v3' if cue['mode'] == 'live' else 'old rule'
        old = {'would_pass': bool(cue['old_pass_at']),
               'pass_at_watch_s': round(cue['old_pass_at'] - (t_watch or t_cue), 2) if cue['old_pass_at'] else None,
               'confidence': cue['old_pass_conf'], 'behavior_seen': cue['old_seen']}
        wall = t_cue > 1e9                               # a real cue (replays count from 0)
        summary = {
            'time': datetime.fromtimestamp(t_cue, timezone.utc).isoformat() if wall else None,
            'trick': 'spin', 'attempt': cue['attempt'], 'dog_id': cue['dog_id'], 'dog_name': cue['dog_name'],
            'mode': cue['mode'], 'decided_by': decided_by, 'model': MODEL.name, 'rule': 'SpinRule3',
            'rule_numbers': RULE_NUMBERS,
            'reported': {'result': result, 'confidence': confidence, 'behavior': behavior},
            'new_rule': {'passed_while_watching': cue['pass'] is not None,
                         'first_pass': {k: v for k, v in cue['pass'].items() if k != 't'} if cue['pass'] else None,
                         'all_passes': [{k: v for k, v in p.items() if k != 't'} for p in cue['passes']]},
            'old_rule': old,
            'cue_spoken_s': round((t_watch or now) - t_cue, 2),
            'watched_s': round(now - t_watch, 2) if t_watch else 0.0,
            'pictures': len(rows), 'pictures_per_second': round((len(rows) - 1) / span, 2) if span > 0 else None,
            'facing_answers': len(answered),
            'facing_answers_per_second_while_there_was_a_box': round(run_n / run_s, 2) if run_s > 0 else None,
            'pictures_by_status': status,
            'pictures_replaced_because_the_worker_was_busy': cue['replaced'],
            'infer_ms': {'median': round(ms[len(ms) // 2], 1), 'p90': round(ms[int(len(ms) * 0.9)], 1),
                         'max': round(ms[-1], 1)} if ms else None,
            'chip_error': self._chip.error if self._chip else None,
        }
        d = cue['dir']
        try:
            if d is None:
                stamp = datetime.fromtimestamp(t_cue if wall else time.time(), timezone.utc).strftime('%Y-%m-%d_%H%M%S')
                d = self._notes_root / 'facing_only' / f"{stamp}_spin_{cue['attempt']}"
            d.mkdir(parents=True, exist_ok=True)
            summary['folder'] = str(d)
            with open(d / 'facing.csv', 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(CSV_HEADER)
                for i, r in enumerate(rows):
                    bx = r.get('box') or {}
                    has = 'angle' in r
                    w.writerow([
                        i, (datetime.fromtimestamp(r['now'], timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z') if wall else '',
                        round(r['now'] - t_cue, 4), r['phase'], r['ts'] or '', r['status'],
                        round(r['sin'], 4) if has else '', round(r['cos'], 4) if has else '',
                        round(r['angle'], 1) if has else '', round(r['length'], 3) if has else '',
                        facing_name(r['angle']) if has else '',
                        *[round(bx[k], 4) if k in bx else '' for k in ('x', 'y', 'w', 'h')],
                        round(r['age'], 3) if r.get('age') is not None else '',
                        ('' if r.get('own') is None else int(r['own'])),
                        '' if r['dogs'] is None else r['dogs'],
                        round(r['turned'], 1), r.get('event', ''),
                        round(r['infer_ms'], 1) if 'infer_ms' in r else ''])
            (d / 'spin.json').write_text(json.dumps(summary, indent=1))
            if wall:
                self._notes_root.mkdir(parents=True, exist_ok=True)
                with open(self._notes_root / 'spin_cues.jsonl', 'a') as f:
                    f.write(json.dumps(summary) + '\n')
        except OSError as e:
            logger.warning(f"[SPIN] notes not written: {e}")
        logger.info(f"[SPIN] {cue['mode']} spin #{cue['attempt']} decided by {decided_by}: reported={result}, "
                    f"new rule passed={cue['pass'] is not None} ({len(cue['passes'])} pass(es)), "
                    f"old rule would pass={old['would_pass']}, {summary['pictures_per_second']} pictures a second, "
                    f"{len(answered)} facing answers, status={status}")
        return summary

    def status(self) -> Dict[str, Any]:
        return {'mode': self._mode_fn(), 'available': self.available(), 'cue_open': self._cue is not None,
                'model': MODEL.name, 'chip_error': self._chip.error if self._chip else None}


# ------------------------------------------------------------------ replay

def replay_clip(clip_dir: Path, infer_fn: Callable, out_dir: Path,
                detector_fn: Optional[Callable[[np.ndarray], Any]] = None,
                realtime: bool = True) -> Dict[str, Any]:
    """Run a saved spin clip through this code and the chip, as LIVE.

    realtime=True (as on the robot): the frames arrive at the clip's own
    times; a second thread runs the detector on the chip for every frame the
    detector looked at in the clip, and only when that inference has finished
    is the SAVED box of that frame handed over - so the box is as late, and
    the chip as busy, as in Coach.
    realtime=False (as on the desktop): every 2nd frame, one after the other,
    each with its own saved box when it has one."""
    import cv2
    clip_dir, out_dir = Path(clip_dir), Path(out_dir)
    rows = list(csv.DictReader(open(clip_dir / 'frames.csv')))
    if not rows:
        return {'clip': clip_dir.name, 'error': 'no frames'}
    sf = SpinFacing(infer_fn=infer_fn, mode_fn=lambda: 'live', threaded=realtime, notes_root=out_dir,
                    min_interval_s=MIN_INTERVAL_S)
    sf.begin_cue('replay', clip_dir.name, 1, clip_dir=out_dir / clip_dir.name, now=0.0)
    watch = next((float(r['seconds_from_cue']) for r in rows if r['phase'] == 'watching'), None)

    def box_of(r):
        if r['box_x'] == '':
            return None
        return {'x': float(r['box_x']), 'y': float(r['box_y']), 'w': float(r['box_w']), 'h': float(r['box_h']),
                'conf': float(r['box_conf'] or 0)}

    det = {'slot': None, 'done': 0, 'skipped': 0, 'ms': [], 'late_s': [], 'stop': False}
    wake = threading.Condition()
    t_start = [0.0]

    def det_loop():
        while True:
            with wake:
                while det['slot'] is None and not det['stop']:
                    wake.wait(0.2)
                if det['slot'] is None:
                    return
                (img, r), det['slot'] = det['slot'], None
            t0 = time.perf_counter()
            try:
                detector_fn(img)
            except Exception as e:
                logger.warning(f"[SPIN] replay detector: {e}")
            det['ms'].append((time.perf_counter() - t0) * 1000.0)
            s = float(r['seconds_from_cue'])
            det['late_s'].append((time.perf_counter() - t_start[0]) - (s - float(rows[0]['seconds_from_cue'])))
            sf.set_box(box_of(r), int(r['dogs_in_view']), s, int(r['sensor_timestamp_ns'] or 0) or None)
            det['done'] += 1

    th = None
    if realtime and detector_fn is not None:
        th = threading.Thread(target=det_loop, daemon=True, name='SpinReplayDetector')
        th.start()
    s0 = float(rows[0]['seconds_from_cue'])
    t_start[0] = time.perf_counter()
    for r in rows:
        s = float(r['seconds_from_cue'])
        if watch is not None and s >= watch:
            sf.mark_watching(watch)
        img = cv2.imread(str(clip_dir / r['file']))
        if img is None:
            continue
        ts = int(r['sensor_timestamp_ns'] or 0) or None
        if realtime:
            wait = t_start[0] + (s - s0) - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            if r['dogs_in_view'] != '':
                if th is not None:
                    with wake:
                        if det['slot'] is not None:
                            det['skipped'] += 1
                        det['slot'] = (img, r)
                        wake.notify()
                else:
                    sf.set_box(box_of(r), int(r['dogs_in_view']), s, ts)
        elif r['dogs_in_view'] != '':
            sf.set_box(box_of(r), int(r['dogs_in_view']), s, ts)
        sf.offer(img, s, ts, rotated=True)
    wall_s = time.perf_counter() - t_start[0]
    if realtime:
        sf.wait_idle(3.0)
    det['stop'] = True
    if th is not None:
        with wake:
            wake.notify()
        th.join(timeout=3.0)
    summary = sf.end_cue('replay', now=float(rows[-1]['seconds_from_cue'])) or {}
    dm, late = sorted(det['ms']), sorted(det['late_s'])
    summary.update({
        'clip': clip_dir.name, 'realtime': realtime, 'frames_in_clip': len(rows),
        'clip_seconds': round(float(rows[-1]['seconds_from_cue']) - s0, 2), 'replay_took_s': round(wall_s, 2),
        'detector': {'frames_in_clip': sum(1 for r in rows if r['dogs_in_view'] != ''),
                     'inferences_run': det['done'], 'skipped_because_busy': det['skipped'],
                     'ms_median': round(dm[len(dm) // 2], 1) if dm else None,
                     'box_late_s_median': round(late[len(late) // 2], 3) if late else None,
                     'box_late_s_max': round(late[-1], 3) if late else None} if th is not None else None})
    try:
        (out_dir / clip_dir.name / 'spin.json').write_text(json.dumps(summary, indent=1))
    except OSError:
        pass
    return summary


# ------------------------------------------------------------------ setting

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


_instance: Optional[SpinFacing] = None
_instance_lock = threading.Lock()


def get_spin_facing() -> SpinFacing:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = SpinFacing()
        return _instance


def peek_spin_facing() -> Optional[SpinFacing]:
    return _instance


def offer_camera_frame(array, now: float, sensor_ts=None, rotated: bool = False, rotate_code=None) -> None:
    """Spin clip recorder's hook. One attribute test while no spin cue is open."""
    sf = _instance
    if sf is not None and sf._cue is not None:
        sf.offer(array, now, sensor_ts, rotated, rotate_code)


def note_detector_boxes(dogs, ai_size, sensor_ts, frame_time) -> None:
    """Detection-loop hook. One attribute test while no spin cue is open."""
    sf = _instance
    if sf is not None and sf._cue is not None:
        sf.note_boxes(dogs, ai_size, sensor_ts, frame_time)


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == 'mode':
        print(f"{SETTING_KEY} = {write_mode(sys.argv[2])}")
    else:
        print(f"{SETTING_KEY} = {read_mode()}   (set with: python -m services.ai.spin_facing mode live|practice|off)")
