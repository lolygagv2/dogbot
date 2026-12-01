#!/usr/bin/env python3
"""Dog Identity v1: treat evidence stills (contract C4, brief R1).

Every beam-confirmed treat gets up to 3 stills, at beam confirm + 0.0 s,
2.0 s and 5.0 s (within 150 ms), from frames the camera is already
producing. Nothing here runs on the dispense thread: the dispenser's beam
callback only drops a note in a queue, and a worker thread does the rest.

Wire (relay amendment 2026-12-01): each JPEG is POSTed to /api/media/upload,
then one top-level JSON frame {type: "photo_upload", image_url, <metadata>}
is sent on the relay socket.

Disk: <media>/evidence/{evidence_id}_{index}.jpg plus a .json sidecar holding
the metadata and whether it has been sent, so unsent stills survive a
restart. Sent oldest first, at most 1 per second, never when older than 24 h;
files are deleted after 7 days.

Only started when the robot profile sets dog_identity_enabled.
"""
import json
import logging
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger('TreatEvidence')

EVIDENCE_OFFSETS_S = (0.0, 2.0, 5.0)
EVIDENCE_OFFSET_TOLERANCE_MS = 150
EVIDENCE_LONG_EDGE_PX = 1024
JPEG_QUALITY = 85
MIN_DET_CONF = 0.40
EVIDENCE_MAX_DETECTIONS = 4
EVIDENCE_ROBOT_DISK_DAYS = 7
DETECTION_MAX_AGE_S = 0.3
UNSENT_MAX_AGE_S = 24 * 3600.0
SEND_MIN_INTERVAL_S = 1.0
# The relay answers each frame with photo_upload_ack {kind, index, ok, photo_id,
# duplicate, evidence_id | scan_id, error?}. A still that is not acked is sent
# again (the relay de-duplicates), up to this many times in all.
ACK_WAIT_S = 30.0
MAX_SEND_ATTEMPTS = 3


# ------------------------------------------------------------------ shared helpers

def encode_jpeg(frame, long_edge_px: int) -> Optional[bytes]:
    """BGR frame -> JPEG quality 85, long edge <= long_edge_px (downscale only), no overlay."""
    import cv2
    h, w = frame.shape[:2]
    scale = long_edge_px / float(max(h, w))
    if scale < 1.0:
        frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return enc.tobytes() if ok else None


def light_level(frame) -> Optional[int]:
    """Mean frame brightness on the 0-100 scale the relay asked for
    (2026-12-01); the status report sends the same scale while the flag is on."""
    try:
        if frame.ndim == 3:
            b, g, r = frame[..., 0], frame[..., 1], frame[..., 2]
            lum = 0.114 * b.mean() + 0.587 * g.mean() + 0.299 * r.mean()
        else:
            lum = float(frame.mean())
        return int(max(0, min(100, round(float(lum) * 100.0 / 255.0))))
    except Exception:
        return None


def ir_mode() -> Optional[bool]:
    """True in night mode, False in day mode, None when the robot cannot know."""
    try:
        from modes.night_mode_controller import get_night_mode_controller
        mode = get_night_mode_controller().get_status().get('mode')
        return {'night': True, 'day': False}.get(mode)
    except Exception:
        return None


def gimbal_offsets() -> Tuple[Optional[float], Optional[float]]:
    try:
        from services.motion.pan_tilt import get_pantilt_service
        o = get_pantilt_service().offsets()
        return o.get('pan'), o.get('tilt')
    except Exception:
        return None, None


def relay_client():
    try:
        from services.cloud import relay_client as rc_mod
        return rc_mod._relay_client
    except Exception:
        return None


def relay_media_path(url: Optional[str]) -> Optional[str]:
    """The relay accepts image_url only in the relative form its upload
    endpoint returned (/api/media/download/<device_id>_<hex>.jpg); an
    absolute https URL is rejected. upload_media_sync() hands back an
    absolute URL, so cut it back to the path."""
    if not url:
        return None
    if url.startswith('http://') or url.startswith('https://'):
        from urllib.parse import urlparse
        return urlparse(url).path or None
    return url


def send_photo_upload(meta: Dict[str, Any], *, filepath: Optional[str] = None,
                      data: Optional[bytes] = None, filename: str = 'image.jpg',
                      rc=None) -> bool:
    """Upload the JPEG to the relay media store, then send the photo_upload
    frame carrying its image_url and the metadata. False when the relay is
    not connected or the upload fails (nothing is sent in that case)."""
    rc = rc or relay_client()
    if rc is None or not getattr(rc, '_connected', False):
        return False
    url = relay_media_path(rc.upload_media_sync(filepath, 'image/jpeg', filename=filename, data=data))
    if not url:
        return False
    rc.send_message({'type': 'photo_upload', 'image_url': url, **meta})
    return True


# ------------------------------------------------------------------ evidence service

class TreatEvidenceService:
    def __init__(self, directory: Optional[Path] = None, detector=None, dispenser=None):
        if directory is None:
            from core.data.wimz_store import MEDIA_DIR
            directory = MEDIA_DIR / 'evidence'
        self.dir = Path(directory)
        self._detector = detector
        self._dispenser = dispenser
        self._q: "queue.Queue" = queue.Queue()
        self._lock = threading.Lock()
        self._last_fire: Optional[float] = None
        self._by_fire: Dict[float, str] = {}
        self._running = False
        self._send_wake = threading.Event()

    # ---- wiring -------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.dir.mkdir(parents=True, exist_ok=True)
        if self._dispenser is None:
            from services.reward.dispenser import get_dispenser_service
            self._dispenser = get_dispenser_service()
        self._dispenser._evidence_lookup = self.evidence_id_for
        self._dispenser._beam_listener = self.on_beam
        threading.Thread(target=self._capture_loop, daemon=True, name='EvidenceCapture').start()
        threading.Thread(target=self._send_loop, daemon=True, name='EvidenceSend').start()
        logger.info(f"[EVIDENCE] treat evidence stills on -> {self.dir}")

    def detector(self):
        if self._detector is None:
            from services.perception.detector import get_detector_service
            self._detector = get_detector_service()
        return self._detector

    # ---- beam callback (GPIO alert thread): note and return -----------

    def on_beam(self, break_mono: float) -> None:
        d = self._dispenser
        if d is None or not d.is_dispensing:
            return                              # unjam / calibration / stray break
        fire = d.dispense_started_mono
        with self._lock:
            if fire == self._last_fire:
                return                          # second treat of the same dispense
            from core.data.ids import uuid7
            evidence_id = uuid7()
            self._last_fire = fire
            self._by_fire = {fire: evidence_id}
        self._q.put_nowait((break_mono, evidence_id))

    def evidence_id_for(self, fire_mono: float) -> Optional[str]:
        """evidence_id of the dispense that fired at fire_mono (None when the
        beam never confirmed it)."""
        with self._lock:
            return self._by_fire.get(fire_mono)

    # ---- capture ------------------------------------------------------

    def _capture_loop(self) -> None:
        while self._running:
            try:
                t0, evidence_id = self._q.get(timeout=1.0)
            except queue.Empty:
                continue
            # One short-lived thread per treat so a second treat inside 5 s
            # still gets its own stills on time.
            threading.Thread(target=self._capture_treat, args=(t0, evidence_id),
                             daemon=True, name='EvidenceTreat').start()

    def _capture_treat(self, t0: float, evidence_id: str) -> None:
        for index, offset in enumerate(EVIDENCE_OFFSETS_S):
            try:
                self._capture_one(t0, evidence_id, index, offset)
            except Exception as e:
                logger.warning(f"[EVIDENCE] {evidence_id} index {index} skipped: {e}")
        self._send_wake.set()

    def _frame_near(self, target_mono: float):
        """The camera frame taken closest to target_mono, if one falls inside
        the tolerance; else None. Never waits past target + tolerance."""
        tol = EVIDENCE_OFFSET_TOLERANCE_MS / 1000.0
        det = self.detector()
        while True:
            frame, taken_wall = det.get_last_frame_with_timestamp()
            now_mono, now_wall = time.monotonic(), time.time()
            if frame is not None and taken_wall > 0:
                taken_mono = now_mono - (now_wall - taken_wall)
                if abs(taken_mono - target_mono) <= tol:
                    return frame, taken_mono
            if now_mono > target_mono + tol:
                return None, None
            time.sleep(0.01)

    def _capture_one(self, t0: float, evidence_id: str, index: int, offset: float) -> None:
        target = t0 + offset
        wait = target - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        frame, taken_mono = self._frame_near(target)
        if frame is None:
            logger.info(f"[EVIDENCE] {evidence_id} index {index}: no frame at +{offset:.1f}s, skipped")
            return
        jpeg = encode_jpeg(frame, EVIDENCE_LONG_EDGE_PX)
        if not jpeg:
            logger.info(f"[EVIDENCE] {evidence_id} index {index}: encode failed, skipped")
            return
        boxes = self.detector().get_latest_detections(DETECTION_MAX_AGE_S) or []
        boxes = [b for b in boxes if b.get('conf', 0) >= MIN_DET_CONF][:EVIDENCE_MAX_DETECTIONS]
        pan, tilt = gimbal_offsets()
        meta = {'kind': 'treat_evidence', 'evidence_id': evidence_id, 'index': index,
                'offset_ms': int(round((taken_mono - t0) * 1000)),
                'light_level': light_level(frame), 'ir_mode': ir_mode(),
                'pan_deg': pan, 'tilt_deg': tilt, 'detections': boxes}
        stem = f"{evidence_id}_{index}"
        tmp = self.dir / f".{stem}.jpg.tmp"
        tmp.write_bytes(jpeg)
        os.replace(tmp, self.dir / f"{stem}.jpg")
        self._write_sidecar(stem, {'meta': meta, 'captured_at': time.time(), 'sent': False})
        logger.info(f"[EVIDENCE] {stem}.jpg offset_ms={meta['offset_ms']} "
                    f"detections={len(boxes)} bytes={len(jpeg)}")

    def _write_sidecar(self, stem: str, doc: Dict[str, Any]) -> None:
        tmp = self.dir / f".{stem}.json.tmp"
        tmp.write_text(json.dumps(doc))
        os.replace(tmp, self.dir / f"{stem}.json")

    # ---- send ---------------------------------------------------------

    def unsent(self, now: Optional[float] = None) -> List[Tuple[str, Dict[str, Any]]]:
        """(stem, sidecar) of stills the relay has not acknowledged, not older
        than 24 h, oldest first. One already sent is due again only after
        ACK_WAIT_S without an ack, and at most MAX_SEND_ATTEMPTS times."""
        now = now or time.time()
        rows = []
        for p in self.dir.glob('*.json'):
            try:
                doc = json.loads(p.read_text())
            except Exception:
                continue
            if doc.get('acked') or now - float(doc.get('captured_at') or 0) > UNSENT_MAX_AGE_S:
                continue
            if int(doc.get('attempts') or 0) >= MAX_SEND_ATTEMPTS:
                continue
            if doc.get('sent_at') and now - float(doc['sent_at']) < ACK_WAIT_S:
                continue
            if not (self.dir / f"{p.stem}.jpg").is_file():
                continue
            rows.append((p.stem, doc))
        rows.sort(key=lambda r: (r[1].get('captured_at') or 0, r[0]))
        return rows

    def send_next(self, rc=None) -> Optional[bool]:
        """Send the oldest unsent still. None = nothing to send, True = sent,
        False = relay down or upload failed (it stays queued)."""
        rows = self.unsent()
        if not rows:
            return None
        stem, doc = rows[0]
        ok = send_photo_upload(doc['meta'], filepath=str(self.dir / f"{stem}.jpg"),
                               filename=f"{stem}.jpg", rc=rc)
        if ok:
            doc['sent'] = True
            doc['sent_at'] = time.time()
            doc['attempts'] = int(doc.get('attempts') or 0) + 1
            self._write_sidecar(stem, doc)
            logger.info(f"[EVIDENCE] sent {stem}.jpg (attempt {doc['attempts']})")
        return ok

    def on_ack(self, ack: Dict[str, Any]) -> None:
        """photo_upload_ack for a treat_evidence still: stop re-sending it.
        ok or duplicate = the relay has it; a rejection is final too."""
        if ack.get('kind') != 'treat_evidence' or ack.get('evidence_id') is None:
            return
        stem = f"{ack.get('evidence_id')}_{ack.get('index')}"
        path = self.dir / f"{stem}.json"
        try:
            doc = json.loads(path.read_text())
        except Exception:
            return
        doc['acked'] = True
        doc['ack'] = {k: ack.get(k) for k in ('ok', 'photo_id', 'duplicate', 'error')}
        self._write_sidecar(stem, doc)
        if not ack.get('ok'):
            logger.warning(f"[EVIDENCE] relay rejected {stem}.jpg: {ack.get('error')}")

    def prune(self, now: Optional[float] = None) -> int:
        now = now or time.time()
        removed = 0
        for p in self.dir.iterdir():
            try:
                if now - p.stat().st_mtime > EVIDENCE_ROBOT_DISK_DAYS * 86400.0:
                    p.unlink()
                    removed += 1
            except OSError:
                pass
        return removed

    def _send_loop(self) -> None:
        last_prune = 0.0
        while self._running:
            try:
                if time.time() - last_prune > 3600.0:
                    last_prune = time.time()
                    n = self.prune()
                    if n:
                        logger.info(f"[EVIDENCE] pruned {n} file(s) older than 7 days")
                res = self.send_next()
            except Exception as e:
                logger.warning(f"[EVIDENCE] send loop: {e}")
                res = False
            if res is True:
                time.sleep(SEND_MIN_INTERVAL_S)             # at most 1 per second
            elif res is False:
                time.sleep(5.0)                             # relay down: try again shortly
            else:
                self._send_wake.wait(5.0)
                self._send_wake.clear()


_service: Optional[TreatEvidenceService] = None


def handle_ack(ack: Dict[str, Any]) -> None:
    if _service is not None:
        _service.on_ack(ack)


def start_if_enabled() -> Optional[TreatEvidenceService]:
    """Called once at startup. Does nothing unless dog_identity_enabled is set."""
    global _service
    from core import dog_identity
    if not dog_identity.enabled():
        return None
    if _service is None:
        _service = TreatEvidenceService()
        _service.start()
    return _service
