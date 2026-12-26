#!/usr/bin/env python3
"""Dog Identity v1: scan_for_dogs (contract C7, brief R3).

Gimbal-only sweep: tilt to centre, pan from the far-left limit in steps of 45
real degrees to the far-right limit, one detector pass per position, a padded
crop per dog box. Only crops leave the robot (uploaded from memory, never
written to disk); full frames are dropped as soon as they are cropped.

Angles follow `look`: servo units, pan + = right. offset_deg is converted to
the same units, so pan_deg + offset_deg can be passed straight to look_at.
"""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from services.media.treat_evidence import (JPEG_QUALITY, MIN_DET_CONF, encode_jpeg, ir_mode,
                                           light_level, relay_client, relay_media_path)

logger = logging.getLogger('DogScan')

SCAN_PAN_STEP_DEG = 45
SCAN_SETTLE_MS = 400
SCAN_MAX_DETECTIONS = 12
SCAN_CROP_PAD_FRAC = 0.25
SCAN_CROP_LONG_EDGE_PX = 512
SCAN_HARD_TIMEOUT_S = 15.0
SCAN_MIN_INTERVAL_S = 30
UPLOAD_WAIT_S = 4.0             # how long the reply waits for crop uploads still in flight

_last_scan_start = 0.0
_rate_lock = threading.Lock()


def hfov_deg() -> float:
    """Horizontal field of view: the existing constant (camera_hfov_deg in
    the robot profile overrides it)."""
    try:
        from config.config_loader import get_config
        v = get_config().raw.get('camera_hfov_deg')
        if v:
            return float(v)
    except Exception:
        pass
    from services.motion.visual_heading import DEFAULT_HFOV_DEG
    return float(DEFAULT_HFOV_DEG)


def crop_box(frame, box: Dict[str, float]):
    """The box grown by 25 % of its width / height on each side, clamped to the frame."""
    fh, fw = frame.shape[:2]
    x1 = max(0, int(round((box['x'] - SCAN_CROP_PAD_FRAC * box['w']) * fw)))
    x2 = min(fw, int(round((box['x'] + (1 + SCAN_CROP_PAD_FRAC) * box['w']) * fw)))
    y1 = max(0, int(round((box['y'] - SCAN_CROP_PAD_FRAC * box['h']) * fh)))
    y2 = min(fh, int(round((box['y'] + (1 + SCAN_CROP_PAD_FRAC) * box['h']) * fh)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2]


def order_and_number(found: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the 12 highest-conf boxes, then number n = 1.. by pan position
    (left to right), then by box x."""
    kept = sorted(found, key=lambda d: -d['conf'])[:SCAN_MAX_DETECTIONS]
    kept.sort(key=lambda d: (d['frame_index'], d['x']))
    for n, d in enumerate(kept, 1):
        d['n'] = n
    return kept


def rate_limited(now: Optional[float] = None) -> bool:
    now = time.monotonic() if now is None else now
    with _rate_lock:
        return _last_scan_start > 0 and now - _last_scan_start < SCAN_MIN_INTERVAL_S


def run_scan(rx_mono: float, dog_id: Optional[str], command_id: Optional[str],
             pantilt=None, detector=None, rc=None) -> Dict[str, Any]:
    """The C7 sequence. Returns the reply dict ({'ok': True, ...}) or
    {'ok': False, 'code': ...}. The caller has already checked the flag, the
    rate limit and the mode."""
    global _last_scan_start
    from core.data.ids import uuid7
    if pantilt is None:
        from services.motion.pan_tilt import get_pantilt_service
        pantilt = get_pantilt_service()
    if detector is None:
        from services.perception.detector import get_detector_service
        detector = get_detector_service()
    rc = rc or relay_client()
    scan_id = uuid7()
    units_per_deg = float(getattr(pantilt, 'pan_units_per_degree', 1.0) or 1.0)
    fov = hfov_deg()
    found: List[Dict[str, Any]] = []
    lights: List[int] = []
    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix='ScanUpload')

    def upload(jpeg: bytes, name: str) -> Optional[str]:
        if rc is None or not getattr(rc, '_connected', False):
            return None
        return relay_media_path(
            rc.upload_media_sync(None, 'image/jpeg', filename=name, data=jpeg, timeout=8.0))

    def at_position(index: int, offsets: Dict[str, float]) -> None:
        shot = detector.request_detection(timeout_s=1.5)
        if not shot:
            logger.info(f"[SCAN] {scan_id} position {index}: no frame")
            return
        frame = shot['frame']
        lv = light_level(frame)
        if lv is not None:
            lights.append(lv)
        for box in shot['boxes']:
            if box['conf'] < MIN_DET_CONF:
                continue
            crop = crop_box(frame, box)
            jpeg = encode_jpeg(crop, SCAN_CROP_LONG_EDGE_PX) if crop is not None else None
            det = {'frame_index': index, 'pan_deg': offsets.get('pan'), 'tilt_deg': offsets.get('tilt'),
                   'x': box['x'], 'conf': box['conf'], 'box_h_frac': round(box['h'], 4),
                   'offset_deg': round((box['x'] + box['w'] / 2.0 - 0.5) * fov * units_per_deg, 1),
                   'light_level': lv, 'upload': None}
            if jpeg:
                det['upload'] = pool.submit(upload, jpeg, f"{scan_id}_{index}_{len(found)}.jpg")
            found.append(det)
        del frame                                   # full frames are never kept

    with _rate_lock:
        _last_scan_start = time.monotonic()
    try:
        sweep = pantilt.scan_sweep(SCAN_PAN_STEP_DEG, SCAN_SETTLE_MS / 1000.0,
                                   rx_mono + SCAN_HARD_TIMEOUT_S, at_position)
        if not sweep.get('ok'):
            with _rate_lock:
                _last_scan_start = 0.0              # a refused scan does not start the 30 s clock
            return {'ok': False, 'code': sweep.get('code') or 'unavailable'}

        kept = order_and_number(found)
        night = ir_mode()
        sent = 0
        deadline = time.monotonic() + UPLOAD_WAIT_S
        for d in kept:
            url = None
            if d['upload'] is not None:
                try:
                    url = d['upload'].result(timeout=max(0.1, deadline - time.monotonic()))
                except Exception as e:
                    logger.warning(f"[SCAN] {scan_id} crop {d['n']} upload: {e}")
            if url and rc is not None:
                rc.send_message({'type': 'photo_upload', 'image_url': url, 'kind': 'scan_crop',
                                 'scan_id': scan_id, 'index': d['n'], 'light_level': d['light_level'],
                                 'ir_mode': night, 'pan_deg': d['pan_deg'], 'tilt_deg': d['tilt_deg']})
                sent += 1
        duration_ms = int((time.monotonic() - rx_mono) * 1000)
        reply = {
            'ok': True, 'scan_id': scan_id, 'partial': bool(sweep.get('partial')),
            'duration_ms': duration_ms, 'positions': int(sweep.get('positions') or 0),
            'light_level': int(round(sum(lights) / len(lights))) if lights else None,
            'ir_mode': night,
            'detections': [{'n': d['n'], 'frame_index': d['frame_index'], 'pan_deg': d['pan_deg'],
                            'tilt_deg': d['tilt_deg'], 'offset_deg': d['offset_deg'],
                            'box_h_frac': d['box_h_frac'], 'conf': d['conf']} for d in kept],
        }
        logger.info(f"[SCAN] {scan_id} positions={reply['positions']} detections={len(kept)} "
                    f"crops_sent={sent} partial={reply['partial']} duration_ms={duration_ms}")
        _emit_event_later(reply, dog_id, command_id)
        return reply
    except Exception:
        with _rate_lock:
            _last_scan_start = 0.0                  # a failed scan does not start the 30 s clock
        raise
    finally:
        pool.shutdown(wait=False)


def _emit_event_later(reply: Dict[str, Any], dog_id: Optional[str], command_id: Optional[str]) -> None:
    """dog_scan event (C11), queued just after the command reply goes out."""
    def _emit():
        try:
            from services.cloud.event_emitter import get_event_emitter
            get_event_emitter().emit('dog_scan', {
                'scan_id': reply['scan_id'], 'n_detections': len(reply['detections']),
                'positions': reply['positions'], 'partial': reply['partial'],
                'duration_ms': reply['duration_ms'], 'source': 'connector',
                'command_id': command_id}, dog_id=dog_id, id_method='explicit', resolve_dog=False)
        except Exception as e:
            logger.error(f"[SCAN] dog_scan event not emitted: {e}")
    t = threading.Timer(0.3, _emit)
    t.daemon = True
    t.start()
