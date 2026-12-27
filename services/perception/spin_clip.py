#!/usr/bin/env python3
"""
services/perception/spin_clip.py - every camera frame of a Coach "spin" cue (2026-12-27).

The detection loop only looks at about 7-10 frames a second and loses a
spinning dog; the camera delivers 30. During a spin cue this saves EVERY frame
the camera delivers, full frame, from the cue until the answer window ends,
without waiting for the detector. The detector's box is written next to the
frame it was found on, when there is one.

How: Picamera2 calls `post_callback` for every completed frame in its own
thread. While a clip is open the hook copies the main-stream picture and its
timing into a queue; a writer thread turns them into JPEGs. While no clip is
open the hook returns at once. Spin is still judged by the old rule: this only
records.

  /data/spin_clips/<UTC day>_<HHMMSS>_spin_<attempt>_<id>/
      frames/000000.jpg ...      full frames (same rotation as the video)
      frames.csv                 one row per frame: times, exposure, box
      clip.json                  the cue, the result, measured frames per second

The last 20 clips are kept; older ones are removed when a new clip starts.
"""
import csv
import json
import logging
import queue
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger('SpinClip')

CLIP_DIR = Path('/data/spin_clips')
KEEP_CLIPS = 20
MAX_CLIP_S = 45.0            # safety stop if the cue never ends
QUEUE_FRAMES = 90            # about 3 s of frames waiting for the writer
JPEG_QUALITY = 90
MIN_DET_CONF = 0.25
TRICKS = ('spin',)

CSV_HEADER = ['frame', 'file', 'time_utc', 'seconds_from_cue', 'seconds_from_watch_start', 'phase',
              'sensor_timestamp_ns', 'exposure_us', 'frame_duration_us', 'analogue_gain',
              'box_x', 'box_y', 'box_w', 'box_h', 'box_conf', 'dogs_in_view']


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'


def prune(root: Path = CLIP_DIR, keep: int = KEEP_CLIPS) -> List[str]:
    """Remove the oldest clip folders so that at most `keep` remain."""
    try:
        clips = sorted(p for p in root.iterdir() if p.is_dir() and (p / 'clip.json').exists())
    except FileNotFoundError:
        return []
    gone = []
    for p in clips[:max(0, len(clips) - keep)]:
        shutil.rmtree(p, ignore_errors=True)
        gone.append(p.name)
    return gone


class SpinClip:
    def __init__(self, root: Path = CLIP_DIR, keep: int = KEEP_CLIPS):
        self.root, self.keep = Path(root), keep
        self._lock = threading.Lock()
        self._clip: Optional[Dict[str, Any]] = None      # the open clip
        self._q: "queue.Queue" = queue.Queue(maxsize=QUEUE_FRAMES)
        self._writer: Optional[threading.Thread] = None
        self._hooked = None                               # camera object carrying our hook
        self.rotate_code = None                           # cv2 rotate code, same as the video

    # ---- camera side ---------------------------------------------------
    def hook_camera(self, camera) -> bool:
        """Ask the camera to hand over every frame. False = this camera
        cannot (USB camera): the detection loop's frames are used instead."""
        try:
            if camera is None or not hasattr(camera, 'post_callback') or not hasattr(camera, 'capture_request'):
                self._hooked = None
                return False
            camera.post_callback = self._on_request
            self._hooked = camera
            return True
        except Exception as e:
            logger.warning(f"[SPIN-CLIP] could not hook the camera: {e}")
            self._hooked = None
            return False

    @property
    def active(self) -> bool:
        return self._clip is not None

    def _on_request(self, request) -> None:
        """Camera thread, every frame. Must stay cheap and never raise."""
        clip = self._clip
        if clip is None:
            return
        try:
            now = time.time()
            if now - clip['t_cue'] > MAX_CLIP_S:
                return
            md = request.get_metadata() or {}
            self._push(clip, request.make_array('main'), now, md)
        except Exception as e:
            clip['errors'] += 1
            if clip['errors'] == 1:
                logger.warning(f"[SPIN-CLIP] frame hook failed: {e}")

    def offer_loop_frame(self, frame, frame_time: float) -> None:
        """Fallback for a camera without the hook: the detection loop's frames."""
        clip = self._clip
        if clip is None or self._hooked is not None or frame is None:
            return
        clip['source'] = 'detection_loop'
        self._push(clip, frame.copy(), frame_time, {}, rotated=True)

    def _push(self, clip, array, now: float, md: Dict[str, Any], rotated: bool = False) -> None:
        item = (clip, clip['n_seen'], array, now, md, rotated)
        clip['n_seen'] += 1
        try:
            self._q.put_nowait(item)
        except queue.Full:
            clip['dropped'] += 1

    def note_boxes(self, dogs, ai_size: Tuple[int, int], sensor_ts: Optional[int], frame_time: float) -> None:
        """Detection loop: what the detector found on the frame with this
        sensor timestamp (or, without one, at this time)."""
        clip = self._clip
        if clip is None:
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
        row = {'t': frame_time, 'dogs': n}
        if best is not None:
            row.update(x=round(best.x1 / w_px, 4), y=round(best.y1 / h_px, 4),
                       w=round((best.x2 - best.x1) / w_px, 4), h=round((best.y2 - best.y1) / h_px, 4),
                       conf=round(float(best.confidence), 3))
        with self._lock:
            clip['boxes'].append((sensor_ts, row))

    # ---- Coach side ----------------------------------------------------
    def begin(self, trick: str, dog_id: Optional[str], dog_name: Optional[str], attempt: int,
              now: Optional[float] = None) -> Optional[str]:
        """The cue is about to be spoken."""
        if trick not in TRICKS:
            return None
        if self._clip is not None:
            self.end('superseded')
        now = now if now is not None else time.time()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            gone = prune(self.root, self.keep - 1)
            if gone:
                logger.info(f"[SPIN-CLIP] removed {len(gone)} old clip(s), keeping the last {self.keep}")
            cid = uuid.uuid4().hex[:12]
            d = self.root / f"{datetime.fromtimestamp(now, timezone.utc).strftime('%Y-%m-%d_%H%M%S')}_{trick}_{attempt}_{cid}"
            (d / 'frames').mkdir(parents=True)
        except Exception as e:
            logger.warning(f"[SPIN-CLIP] could not start a clip: {e}")
            return None
        self._clip = {'id': cid, 'dir': d, 'trick': trick, 'dog_id': dog_id, 'dog_name': dog_name,
                      'attempt': attempt, 't_cue': now, 't_watch': None, 't_end': None,
                      'n_seen': 0, 'dropped': 0, 'errors': 0, 'written': 0, 'boxes': [], 'rows': [],
                      'source': 'camera_every_frame' if self._hooked is not None else 'detection_loop'}
        if self._writer is None or not self._writer.is_alive():
            self._writer = threading.Thread(target=self._write_loop, name='SpinClipWriter', daemon=True)
            self._writer.start()
        logger.info(f"[SPIN-CLIP] recording {d.name} ({self._clip['source']})")
        return cid

    def mark_watching(self, now: Optional[float] = None) -> None:
        clip = self._clip
        if clip is not None and clip['t_watch'] is None:
            clip['t_watch'] = now if now is not None else time.time()

    def end(self, result: Optional[str] = None, confidence: Optional[float] = None,
            behavior: Optional[str] = None, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """The answer window is over: stop taking frames and finish the files
        (in the writer thread, so Coach does not wait)."""
        clip = self._clip
        if clip is None:
            return None
        self._clip = None
        clip['t_end'] = now if now is not None else time.time()
        clip['reported'] = {'result': result, 'confidence': confidence, 'behavior': behavior}
        self._q.put((clip, None, None, None, None, None))        # end marker, may wait for room
        return {'id': clip['id'], 'folder': str(clip['dir'])}

    # ---- writer thread -------------------------------------------------
    def _write_loop(self) -> None:
        import cv2
        while True:
            clip, idx, array, t, md, rotated = self._q.get()
            try:
                if idx is None:
                    self._finish(clip)
                    clip['finished'] = True
                    continue
                if clip.get('finished'):
                    continue                 # a frame that arrived after the end
                if not rotated and self.rotate_code is not None:
                    array = cv2.rotate(array, self.rotate_code)
                name = f"{idx:06d}.jpg"
                cv2.imwrite(str(clip['dir'] / 'frames' / name), array, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                clip['written'] += 1
                clip['size'] = [int(array.shape[1]), int(array.shape[0])]
                clip['rows'].append({'frame': idx, 'file': f"frames/{name}", 't': t,
                                     'sensor_ts': md.get('SensorTimestamp'), 'exposure_us': md.get('ExposureTime'),
                                     'frame_duration_us': md.get('FrameDuration'), 'gain': md.get('AnalogueGain')})
            except Exception as e:
                logger.warning(f"[SPIN-CLIP] writer: {e}")

    def _finish(self, clip: Dict[str, Any]) -> None:
        rows = clip['rows']
        with self._lock:
            boxes = list(clip['boxes'])
        by_ts = {ts: b for ts, b in boxes if ts is not None}
        loose = [b for ts, b in boxes if ts is None]
        # Frame times: the sensor's own clock is exact between frames; pin it
        # to the wall clock with the smallest delay seen in this clip.
        offs = [r['t'] - r['sensor_ts'] / 1e9 for r in rows if r['sensor_ts']]
        off = min(offs) if offs else None
        t_cue, t_watch, matched = clip['t_cue'], clip['t_watch'], 0
        with open(clip['dir'] / 'frames.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(CSV_HEADER)
            for r in rows:
                t = (r['sensor_ts'] / 1e9 + off) if (r['sensor_ts'] and off is not None) else r['t']
                r['t_frame'] = t
                b = by_ts.get(r['sensor_ts']) if r['sensor_ts'] else None
                if b is None and loose:
                    near = min(loose, key=lambda x: abs(x['t'] - r['t']))
                    b = near if abs(near['t'] - r['t']) < 0.005 else None
                matched += b is not None
                w.writerow([r['frame'], r['file'], _iso(t), round(t - t_cue, 4),
                            round(t - t_watch, 4) if t_watch else '',
                            'watching' if (t_watch and t >= t_watch) else 'cue_spoken',
                            r['sensor_ts'] or '', r['exposure_us'] or '', r['frame_duration_us'] or '',
                            round(r['gain'], 3) if r['gain'] else '',
                            *([b.get('x', ''), b.get('y', ''), b.get('w', ''), b.get('h', ''), b.get('conf', ''), b['dogs']]
                              if b else ['', '', '', '', '', ''])])
        ts = [r['t_frame'] for r in rows]
        gaps = [b - a for a, b in zip(ts, ts[1:])]
        exps = [r['exposure_us'] for r in rows if r['exposure_us']]
        summary = {
            'clip_id': clip['id'], 'trick': clip['trick'], 'attempt': clip['attempt'],
            'dog_id': clip['dog_id'], 'dog_name': clip['dog_name'],
            'cue_time_utc': _iso(t_cue), 'watch_start_utc': _iso(t_watch) if t_watch else None,
            'end_time_utc': _iso(clip['t_end']), 'seconds': round(clip['t_end'] - t_cue, 2),
            'reported': clip.get('reported'), 'judged_by': 'old spin rule (this clip only records)',
            'source': clip['source'], 'frame_size': clip.get('size'), 'jpeg_quality': JPEG_QUALITY,
            'frames_from_camera': clip['n_seen'], 'frames_saved': clip['written'],
            'frames_dropped': clip['dropped'], 'hook_errors': clip['errors'],
            'frames_per_second': round((len(ts) - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 1 and ts[-1] > ts[0] else None,
            'longest_gap_ms': round(max(gaps) * 1000, 1) if gaps else None,
            'exposure_us': {'min': min(exps), 'median': sorted(exps)[len(exps) // 2], 'max': max(exps)} if exps else None,
            'detector_frames': len(boxes), 'detector_frames_with_dog': sum(1 for _, b in boxes if 'x' in b),
            'frames_with_detector_result': matched,
        }
        with open(clip['dir'] / 'clip.json', 'w') as f:
            json.dump(summary, f, indent=1)
        clip['rows'], clip['boxes'] = [], []
        logger.info(f"[SPIN-CLIP] {clip['dir'].name}: {summary['frames_saved']} frames in {summary['seconds']} s "
                    f"({summary['frames_per_second']} a second), dropped {summary['frames_dropped']}, "
                    f"boxes on {summary['detector_frames_with_dog']} of {summary['detector_frames']} detector frames")

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Tests: wait until the writer has finished everything queued."""
        end = time.time() + timeout
        while time.time() < end:
            if self._q.empty() and self._clip is None:
                time.sleep(0.15)
                if self._q.empty():
                    return True
            time.sleep(0.02)
        return False


_instance: Optional[SpinClip] = None


def get_spin_clip() -> SpinClip:
    global _instance
    if _instance is None:
        _instance = SpinClip()
    return _instance


def peek_spin_clip() -> Optional[SpinClip]:
    return _instance
