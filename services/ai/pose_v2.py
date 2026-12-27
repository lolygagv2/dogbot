#!/usr/bin/env python3
"""
services/ai/pose_v2.py - picture classifier for the dog's posture (pose_v2),
COACH MODE ONLY (2026-12-27).

Model: /data/models/pose_v2/pose_v2_h8.hef (ResNet-18, Hailo-8), described by
spec.json next to it. Classes, in output order: sit, upright, lie, other.
dogpose_14 and every other model are untouched: this is a second network on
the same chip, run in the gaps between the detector's own inferences.

What it does: from the moment Coach gives a cue until the answer is judged,
about 5 times a second, it cuts the dog out of the live frame exactly as
Frame Feed does (box + 15 % each side, clipped, long edge at most 512 px,
JPEG 85), letterboxes it to 224 x 224 on grey 114 (PIL bilinear, as the model
was trained) and classifies it.

Setting `pose_v2_mode` (robot settings table):
  practice (default)  it only writes notes; the current rules decide.
  live                for "sit" and "lie down" ONLY it decides instead of the
                      current rules: pass = at least 4 of the last 6 answers
                      are the asked pose at >= 0.7. Everything else unchanged.
                      The notes still say what the current rules would have said.
  off                 nothing runs.
Change it with:  env_new/bin/python -m services.ai.pose_v2 mode practice|live|off
Setting `pose_model` chooses the model: v2 or v4 (each in /data/models/pose_<name>).
Change it with:  env_new/bin/python -m services.ai.pose_v2 model v2|v4
Both are read at the start of each cue, no restart needed. The notes and the
video text carry the model's name.

Notes, one folder per cue: /data/pose_v2/cues/<day>/<time>_<trick>_<n>_<id>/
  cue.json   time, dog, trick, every picture's 4 scores, what the current
             rules decided, what v2 would have decided at 0.8 and at 0.7,
             and whether the dog was too close or cut off
  NNN.jpg    the pictures themselves (exactly what the model was given)
and one summary line per cue in /data/pose_v2/cues.jsonl. Nothing here is
deleted automatically.
"""
import io
import json
import logging
import os
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger('PoseV2')

# Models that can be chosen with the setting `pose_model`. Each has its own
# folder and spec.json; v2 and v4 share input, crop, letterbox, class order
# and output layout (v4's spec says so), and the outputs are asked from
# HailoRT as FLOAT32, so each model's own dequantization numbers are applied
# by HailoRT from the .hef.
MODELS = {'v2': Path('/data/models/pose_v2/pose_v2_h8.hef'),
          'v4': Path('/data/models/pose_v4/pose_v4_h8.hef')}
MODEL_SETTING_KEY = 'pose_model'
DEFAULT_MODEL = 'v2'
NOTES_DIR = Path('/data/pose_v2')
SETTING_KEY = 'pose_v2_mode'
MODES = ('off', 'practice', 'live')
DEFAULT_MODE = 'practice'

CLASSES = ('sit', 'upright', 'lie', 'other')     # spec.json class order
INPUT = 224
PAD = 114
SAMPLE_INTERVAL_S = 0.18                         # every 2nd detector frame: 4 to 5 pictures a second
MAX_CUE_S = 60.0                                 # a cue nobody closed ends itself
VOTE_WINDOW = 6
VOTE_NEEDED = 4
LIVE_THRESHOLD = 0.7                             # Morgan, 2026-12-27 (was 0.8 while in practice)
REPORT_THRESHOLDS = (0.8, 0.7)
EDGE_FRAC = 0.02                                 # box within 2 % of a frame edge = cut off
TOO_LARGE_FRAC = 0.85                            # box this tall or wide = too close
MIN_DET_CONF = 0.25
# The pose the rules call 'lie' / 'stand' -> the model's class.
RULE_TO_CLASS = {'sit': 'sit', 'lie': 'lie', 'stand': 'upright'}
LIVE_CLASSES = ('sit', 'lie')                    # LIVE decides these two only


# ------------------------------------------------------------------ pictures

def letterbox_rgb(rgb: np.ndarray) -> np.ndarray:
    """spec.json letterbox: long side to 224 (PIL bilinear), centred on a
    224 x 224 square of (114, 114, 114). rgb: HxWx3 uint8 -> 224x224x3 uint8."""
    from PIL import Image
    h, w = rgb.shape[:2]
    scale = INPUT / float(max(w, h))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    out = np.full((INPUT, INPUT, 3), PAD, dtype=np.uint8)
    top, left = (INPUT - nh) // 2, (INPUT - nw) // 2
    out[top:top + nh, left:left + nw] = small
    return out


def jpeg_to_input(jpeg: bytes) -> np.ndarray:
    from PIL import Image
    return letterbox_rgb(np.asarray(Image.open(io.BytesIO(jpeg)).convert('RGB')))


def softmax(scores) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    e = np.exp(s - s.max())
    return e / e.sum()


def box_notes(box: Dict[str, float]) -> Dict[str, Any]:
    """Too close / cut off, from the box as fractions of the frame."""
    edges = []
    if box['x'] <= EDGE_FRAC:
        edges.append('left')
    if box['x'] + box['w'] >= 1.0 - EDGE_FRAC:
        edges.append('right')
    if box['y'] <= EDGE_FRAC:
        edges.append('top')
    if box['y'] + box['h'] >= 1.0 - EDGE_FRAC:
        edges.append('bottom')
    return {'cut_edges': edges, 'too_close': bool(box['w'] >= TOO_LARGE_FRAC or box['h'] >= TOO_LARGE_FRAC)}


def vote(samples: List[Dict[str, Any]], target: Optional[str], threshold: float) -> Dict[str, Any]:
    """Pass = at some picture, at least 4 of the last 6 answers (that one
    included) are `target` at >= threshold. Only pictures taken while the
    answer was being watched for count (not while the cue was being spoken)."""
    out = {'passed': False, 'at_s': None, 'confidence': None}
    if target is None:
        return out
    seen = [s for s in samples if s.get('phase') == 'watching']
    for i in range(len(seen)):
        last = seen[max(0, i - VOTE_WINDOW + 1):i + 1]
        good = [s for s in last if s['answer'] == target and s['confidence'] >= threshold]
        if len(good) >= VOTE_NEEDED:
            out.update(passed=True, at_s=seen[i].get('t_rel'),
                       confidence=round(float(np.mean([s['confidence'] for s in good])), 3))
            return out
    return out


# ------------------------------------------------------------------ the chip

class _Chip:
    """The model as a second network group on the AI controller's VDevice.
    The detector activates its own network for each inference and lets go
    again; this does the same in between, under the controller's chip lock."""

    def __init__(self, ai, model: str = DEFAULT_MODEL):
        self._ai = ai
        self._vdev = None
        self._ng = None
        self._groups: Dict[str, Any] = {}    # model name -> configured network (per VDevice)
        self.model = model if model in MODELS else DEFAULT_MODEL
        self.error: Optional[str] = None

    def set_model(self, model: str) -> None:
        """Use another model from the next picture on."""
        if model in MODELS and model != self.model and MODELS[model].is_file():
            with self._ai.chip_lock:
                self.model = model
                self._ng = None

    def _configure(self) -> None:
        import hailo_platform as hpf
        if self._vdev is not self._ai.vdevice:
            self._groups = {}                # new VDevice (after sleep): configure again
        if self.model in self._groups:
            (self._hef, self._ng, self._ng_params, self._in_params, self._out_params,
             self._in_name) = self._groups[self.model]
            self._vdev = self._ai.vdevice
            return
        hef = hpf.HEF(str(MODELS[self.model]))
        params = hpf.ConfigureParams.create_from_hef(hef=hef, interface=hpf.HailoStreamInterface.PCIe)
        ng = self._ai.vdevice.configure(hef, params)[0]
        self._hef = hef
        self._ng = ng
        self._ng_params = ng.create_params()
        self._in_params = hpf.InputVStreamParams.make_from_network_group(
            ng, quantized=True, format_type=hpf.FormatType.UINT8)
        self._out_params = hpf.OutputVStreamParams.make_from_network_group(
            ng, quantized=False, format_type=hpf.FormatType.FLOAT32)   # HailoRT dequantizes
        self._in_name = hef.get_input_vstream_infos()[0].name
        self._vdev = self._ai.vdevice
        self._groups[self.model] = (hef, ng, self._ng_params, self._in_params, self._out_params, self._in_name)
        logger.info(f"[POSE] model loaded on the chip: {MODELS[self.model].name}")

    def release(self) -> None:
        """Called (under the chip lock) before the controller releases the VDevice."""
        self._ng = None
        self._vdev = None
        self._groups = {}

    def infer(self, x224: np.ndarray) -> Optional[np.ndarray]:
        """224x224x3 uint8 RGB -> 4 raw scores (dequantized), or None."""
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
                return np.asarray(list(out.values())[0], dtype=np.float32).reshape(-1)[:4]
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                self._ng = None
                self._vdev = None
                self._groups = {}
                logger.warning(f"[POSE] inference failed: {self.error}")
                return None


# ------------------------------------------------------------------ service

class PoseV2:
    def __init__(self, infer_fn: Optional[Callable[[np.ndarray], Optional[np.ndarray]]] = None,
                 notes_dir: Optional[Path] = None, mode_fn: Optional[Callable[[], str]] = None,
                 threaded: bool = True, model_fn: Optional[Callable[[], str]] = None):
        self._model_fn = model_fn or read_model
        self.model = DEFAULT_MODEL
        self._infer = infer_fn
        self._notes = Path(notes_dir) if notes_dir else NOTES_DIR
        self._mode_fn = mode_fn or read_mode
        self._threaded = threaded
        self._lock = threading.Lock()
        self._cue: Optional[Dict[str, Any]] = None
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._thread: Optional[threading.Thread] = None
        self._last_offer = 0.0
        self._chip: Optional[_Chip] = None
        self.dropped = 0

    # ---- wiring ---------------------------------------------------------

    def attach(self, ai) -> bool:
        """Use the AI controller's chip. False when the model file is missing."""
        self.model = self._model_fn()
        if not MODELS[self.model].is_file():
            logger.warning(f"[POSE] {MODELS[self.model]} not found - classifier off")
            return False
        self._chip = _Chip(ai, self.model)
        self._infer = self._chip.infer
        try:
            ai.aux_release_hooks.append(self._chip.release)
        except Exception:
            pass
        logger.info(f"[POSE] attached, model = {self.model}, mode = {self._mode_fn()}")
        return True

    def available(self) -> bool:
        return self._infer is not None

    def _ensure_worker(self) -> None:
        if self._threaded and (self._thread is None or not self._thread.is_alive()):
            self._thread = threading.Thread(target=self._run, daemon=True, name='PoseV2')
            self._thread.start()

    # ---- cue life -------------------------------------------------------

    def begin_cue(self, trick: str, dog_id: Optional[str], dog_name: Optional[str], attempt: int,
                  required_behavior: Optional[str], now: Optional[float] = None) -> None:
        """Coach is about to speak a cue."""
        self.end_cue('abandoned')
        mode = self._mode_fn()
        if mode == 'off' or not self.available():
            return
        now = now if now is not None else time.time()
        want = self._model_fn()                          # the setting is read at each cue
        if want != self.model and self._chip is not None and MODELS[want].is_file():
            self._chip.set_model(want)
        if self._chip is not None:
            self.model = self._chip.model
        elif want in MODELS:
            self.model = want
        target = RULE_TO_CLASS.get(required_behavior or '')
        cue = {'cue_id': uuid.uuid4().hex[:12], 'model': self.model, 'mode': mode, 'trick': trick, 'attempt': int(attempt or 1),
               'dog_id': dog_id, 'dog_name': dog_name, 'required_behavior': required_behavior,
               'target_class': target, 'v2_decides': bool(mode == 'live' and target in LIVE_CLASSES),
               't_cue': now, 't_watch': None, 'samples': [], 'dir': None,
               'rules_pass_at': None, 'rules_pass_conf': None, 'rules_seen': None, 'last': None, 'extra': {}}
        day = datetime.fromtimestamp(now, timezone.utc).strftime('%Y-%m-%d')
        stamp = datetime.fromtimestamp(now, timezone.utc).strftime('%H%M%S')
        cue['dir'] = self._notes / 'cues' / day / f"{stamp}_{trick}_{cue['attempt']}_{cue['cue_id']}"
        try:
            cue['dir'].mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.warning(f"[POSE] cannot write notes: {e}")
            return
        with self._lock:
            self._cue = cue
            self._last_offer = 0.0
        self._ensure_worker()

    def mark_watching(self, now: Optional[float] = None) -> None:
        """The cue has been spoken; the answer window starts now."""
        with self._lock:
            if self._cue is not None:
                self._cue['t_watch'] = now if now is not None else time.time()

    def offer(self, frame, dogs, ai_size: Tuple[int, int], wall: Optional[float] = None) -> None:
        """Detection-loop hook, called right after the detector's own
        inference. One attribute test while no cue is open; never blocks."""
        cue = self._cue
        if cue is None or frame is None:
            return
        now = wall if wall is not None else time.time()
        if now - cue['t_cue'] > MAX_CUE_S:
            self.end_cue('abandoned')
            return
        if now - self._last_offer < SAMPLE_INTERVAL_S:
            return
        self._last_offer = now
        item = (frame, list(dogs or []), ai_size, now)
        if not self._threaded:
            self._process(*item)
            return
        try:
            self._q.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def _run(self) -> None:
        while True:
            try:
                item = self._q.get(timeout=5.0)
            except queue.Empty:
                if self._cue is None:
                    return                               # idle: the next cue starts a new worker
                continue
            try:
                self._process(*item)
            except Exception as e:
                logger.warning(f"[POSE] picture skipped: {e}")

    def _process(self, frame, dogs, ai_size, now: float) -> None:
        from services.perception.frame_feed import crop_jpeg
        cue = self._cue
        if cue is None:
            return
        h, w = ai_size
        boxes = []
        for d in dogs:
            try:
                if float(d.confidence) < MIN_DET_CONF:
                    continue
                x, y = max(0.0, d.x1 / w), max(0.0, d.y1 / h)
                boxes.append({'x': x, 'y': y, 'w': min(1.0 - x, (d.x2 - d.x1) / w),
                              'h': min(1.0 - y, (d.y2 - d.y1) / h), 'conf': float(d.confidence)})
            except Exception:
                continue
        t_watch = cue['t_watch']
        base = {'t': round(now, 3), 't_rel': round(now - (t_watch if t_watch else cue['t_cue']), 2),
                'phase': 'watching' if t_watch and now >= t_watch else 'cue_spoken', 'dogs_in_view': len(boxes)}
        if not boxes:
            with self._lock:
                if self._cue is cue:
                    cue['samples'].append({**base, 'no_dog': True})
            return
        box = max(boxes, key=lambda b: b['conf'])
        jpeg = crop_jpeg(frame, box)                     # Frame Feed's own crop: spec.json margin
        if jpeg is None:
            return
        t0 = time.perf_counter()
        raw = self._infer(jpeg_to_input(jpeg))
        ms = (time.perf_counter() - t0) * 1000.0
        if raw is None:
            with self._lock:
                if self._cue is cue:
                    cue['samples'].append({**base, 'no_answer': True})
            return
        p = softmax(raw)
        k = int(np.argmax(p))
        with self._lock:
            if self._cue is not cue:
                return
            n = len(cue['samples'])
            name = f"{n:03d}.jpg"
            cue['samples'].append({
                **base, 'picture': name,
                'raw': {c: round(float(v), 4) for c, v in zip(CLASSES, raw)},
                'scores': {c: round(float(v), 4) for c, v in zip(CLASSES, p)},
                'answer': CLASSES[k], 'confidence': round(float(p[k]), 4),
                'box': {a: round(float(box[a]), 4) for a in ('x', 'y', 'w', 'h')},
                'box_conf': round(box['conf'], 3), 'infer_ms': round(ms, 1), **box_notes(box)})
            cue['last'] = (CLASSES[k], float(p[k]), now)
        try:
            (cue['dir'] / name).write_bytes(jpeg)
        except OSError as e:
            logger.debug(f"[POSE] picture not saved: {e}")

    # ---- verdicts -------------------------------------------------------

    def note_rules(self, completed: bool, behavior: Optional[str], confidence: Optional[float]) -> None:
        """What the current rules say right now (Coach calls this on every
        look, before a LIVE verdict replaces it), so the notes can always
        tell what the rules would have decided."""
        cue = self._cue
        if cue is None:
            return
        if behavior:
            cue['rules_seen'] = behavior
        if completed and cue['rules_pass_at'] is None:
            cue['rules_pass_at'] = time.time()
            cue['rules_pass_conf'] = confidence

    def note_extra(self, key: str, value: Any) -> None:
        """Anything else worth keeping with this cue (e.g. the "come" verdict)."""
        cue = self._cue
        if cue is not None:
            cue['extra'][key] = value

    def latest_text(self, max_age_s: float = 1.5) -> Optional[str]:
        """'v2: sit 93%' for the video text, while a cue is open and the last
        answer is fresh; None otherwise."""
        cue = self._cue
        last = cue['last'] if cue is not None else None
        if not last or time.time() - last[2] > max_age_s:
            return None
        return f"{cue['model']}: {last[0]} {last[1]:.0%}"

    def live_verdict(self) -> Optional[Tuple[bool, float]]:
        """LIVE setting, sit / lie down only: (passed, confidence). None in
        every other case - the current rules decide."""
        cue = self._cue
        if cue is None or not cue['v2_decides']:
            return None
        with self._lock:
            samples = list(cue['samples'])
        if not any('answer' in s for s in samples[-VOTE_WINDOW:]) and \
                time.time() - (cue['t_watch'] or cue['t_cue']) > 2.0:
            return None                                  # the model is not answering: rules decide
        v = vote([s for s in samples if 'answer' in s], cue['target_class'], LIVE_THRESHOLD)
        return bool(v['passed']), float(v['confidence'] or 0.0)

    def end_cue(self, result: str, confidence: Optional[float] = None,
                behavior: Optional[str] = None, decided_by: Optional[str] = None,
                now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """The cue was judged (or dropped). Writes the notes; returns the summary."""
        with self._lock:
            cue, self._cue = self._cue, None
        if cue is None:
            return None
        now = now if now is not None else time.time()
        answered = [s for s in cue['samples'] if 'answer' in s]
        if result == 'abandoned' and not answered:
            try:
                cue['dir'].rmdir()                       # empty: nothing was saved
            except OSError:
                pass
            return None
        watched = [s for s in answered if s['phase'] == 'watching']
        target = cue['target_class']
        would = {f"{t:.1f}": vote(answered, target, t) for t in REPORT_THRESHOLDS}
        counts: Dict[str, int] = {}
        for s in watched:
            counts[s['answer']] = counts.get(s['answer'], 0) + 1
        summary = {
            'cue_id': cue['cue_id'], 'time': datetime.fromtimestamp(cue['t_cue'], timezone.utc).isoformat(),
            'model': cue['model'],
            'mode': cue['mode'], 'decided_by': decided_by or (cue['model'] if cue['v2_decides'] else 'rules'),
            'dog_id': cue['dog_id'], 'dog_name': cue['dog_name'], 'trick': cue['trick'], 'attempt': cue['attempt'],
            'target_class': target,
            'cue_spoken_s': round((cue['t_watch'] or now) - cue['t_cue'], 2),
            'watched_s': round(now - cue['t_watch'], 2) if cue['t_watch'] else 0.0,
            # What was reported for this cue (by the rules in practice, by v2
            # where v2 decides), and what the current rules said on their own.
            'reported': {'result': result, 'confidence': confidence, 'behavior': behavior},
            'rules': ({'result': result, 'confidence': confidence, 'behavior': behavior} if not cue['v2_decides'] else
                      {'result': 'success' if cue['rules_pass_at'] else 'not_passed_when_v2_decided' if result == 'success'
                       else result, 'confidence': cue['rules_pass_conf'], 'behavior': cue['rules_seen']}),
            'rules_would_pass': bool(cue['rules_pass_at']) if cue['v2_decides'] else (result == 'success'),
            'rules_pass_at_s': round(cue['rules_pass_at'] - (cue['t_watch'] or cue['t_cue']), 2) if cue['rules_pass_at'] else None,
            'rules_pose_seen': cue['rules_seen'],
            'live_pass_mark': LIVE_THRESHOLD,
            'v2_would_pass': {k: v['passed'] for k, v in would.items()} if target else None,
            'v2_vote': would if target else None,
            'v2_answers_while_watching': counts,
            'pictures': len(answered), 'pictures_while_watching': len(watched),
            'frames_no_dog': sum(1 for s in cue['samples'] if s.get('no_dog')),
            'frames_no_answer': sum(1 for s in cue['samples'] if s.get('no_answer')),
            'too_close': sum(1 for s in answered if s['too_close']),
            'cut_off': sum(1 for s in answered if s['cut_edges']),
            'two_dogs': sum(1 for s in cue['samples'] if s.get('dogs_in_view', 0) > 1),
            'folder': str(cue['dir']),
            **cue['extra'],
        }
        try:
            (cue['dir'] / 'cue.json').write_text(json.dumps({**summary, 'samples': cue['samples']}, indent=1))
            with open(self._notes / 'cues.jsonl', 'a') as f:
                f.write(json.dumps(summary) + '\n')
        except OSError as e:
            logger.warning(f"[POSE] notes not written: {e}")
        wp = summary['v2_would_pass']
        if True:
            logger.info(f"[POSE] {cue['model']} {cue['mode']} {cue['trick']} #{cue['attempt']} decided by {summary['decided_by']}: "
                        f"reported={result}{'/' + behavior if behavior else ''}, "
                        f"rules alone={summary['rules']['result']}, v2 at 0.8={wp['0.8'] if wp else 'n/a'}, "
                        f"at 0.7={wp['0.7'] if wp else 'n/a'}, answers={counts}, pictures={len(answered)}, "
                        f"too_close={summary['too_close']}, cut_off={summary['cut_off']}")
        return summary

    def status(self) -> Dict[str, Any]:
        return {'model': self.model, 'mode': self._mode_fn(), 'available': self.available(), 'cue_open': self._cue is not None,
                'dropped': self.dropped, 'chip_error': self._chip.error if self._chip else None}


# ------------------------------------------------------------------ setting

def read_mode() -> str:
    try:
        from core.store import get_store
        val = get_store().get_setting(SETTING_KEY)
    except Exception:
        val = None
    return val if val in MODES else DEFAULT_MODE


def read_model() -> str:
    try:
        from core.store import get_store
        val = get_store().get_setting(MODEL_SETTING_KEY)
    except Exception:
        val = None
    return val if val in MODELS else DEFAULT_MODEL


def write_model(model: str) -> str:
    if model not in MODELS:
        raise ValueError(f"model must be one of {tuple(MODELS)}")
    if not MODELS[model].is_file():
        raise ValueError(f"{MODELS[model]} is missing")
    from core.store import get_store
    get_store().set_setting(MODEL_SETTING_KEY, model)
    return model


def write_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    from core.store import get_store
    get_store().set_setting(SETTING_KEY, mode)
    return mode


_instance: Optional[PoseV2] = None
_instance_lock = threading.Lock()


def get_pose_v2() -> PoseV2:
    global _instance
    with _instance_lock:
        if _instance is None:
            _instance = PoseV2()
        return _instance


def peek_pose_v2() -> Optional[PoseV2]:
    return _instance


def offer_frame(frame, dogs, ai_size, wall=None) -> None:
    """Detection-loop hook. A single attribute test while no cue is open."""
    pv = _instance
    if pv is not None and pv._cue is not None:
        pv.offer(frame, dogs, ai_size, wall)


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == 'mode':
        print(f"{SETTING_KEY} = {write_mode(sys.argv[2])}")
    elif len(sys.argv) == 3 and sys.argv[1] == 'model':
        print(f"{MODEL_SETTING_KEY} = {write_model(sys.argv[2])}")
    else:
        print(f"{MODEL_SETTING_KEY} = {read_model()}, {SETTING_KEY} = {read_mode()}   "
              f"(set with: python -m services.ai.pose_v2 model v2|v4   or   mode practice|live|off)")
