#!/usr/bin/env python3
"""
core/audio/bark_check.py - is the sound the bark detector just reported a real bark? (2026-12-27/28)

The bark detector (core/audio/bark_detector.py) is a loudness gate: any sound
loud enough for long enough becomes a "bark". Its two filters (band energy,
the emotion model's "notbark") rejected 14 of 915 sounds in two weeks. Silent
Guardian, the bark counts and the notifications all take those events.

This check gives every gate event the same test the Coach "speak" trick uses
(services/media/speak_judge.py). The signal scored is the detector's own: the
microphone after the detector's gain (30x, clipped), NOT band-filtered,
resampled to 16 kHz. Its last 3 seconds are scored with YAMNet in 0.975 s
windows every 0.25 s (9 windows), and the sound is a bark when at least one
window

  * has Bark / Bow-wow at SPEAK_MIN_BARK_SCORE (0.30) or more,
  * is a bark by the rule of ai/dog_sound_mapper.py, and
  * scores at least as high as Speech / Music / Singing (voices, TV).

Setting `bark_check` (robot settings table), read at each sound:
  practice (default)  nothing changes; each sound is scored, noted and saved.
  live                a sound that is not a bark is dropped before Silent
                      Guardian or anything else hears of it (it is still
                      reported as a loud noise, as "notbark" sounds are).
  off                 nothing runs.
Change it with:  env_new/bin/python -m core.audio.bark_check mode live|practice|off
Numbers so far:  env_new/bin/python -m core.audio.bark_check report
Test on WAVs:    env_new/bin/python -m core.audio.bark_check test --dir DIR

Notes, in /data/media/bark_clips:
  <UTC time>_<bark|notbark>_<score>.wav   the RAW microphone signal of those
        3 seconds (before the gain and before any filter), 16 kHz mono
  bark_checks.jsonl                       one line per sound (fields below)
  labels.csv                              Morgan's marks (file,label,marked_at)
Clips older than 7 days are deleted, and the oldest when the folder passes
500 MB. If YAMNet cannot run, the sound is let through.

Record fields: time, clip, is_bark (today's verdict), check_mode, drop,
windows, bark_windows, max_bark, max_human, ms, mode (robot mode), own_noise,
peak_db, gain, clip_signal, bark_score_mean, bark_score_max, top_other_label,
top_other_score, distance, peak_energy, duration_ms, dog_name.
"""
import json
import logging
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger('BarkCheck')

SETTING_KEY = 'bark_check'
MODES = ('off', 'practice', 'live')
DEFAULT_MODE = 'practice'
CLIP_DIR = Path('/data/media/bark_clips')
CLIP_DAYS = 7
CLIP_MAX_BYTES = 500 * 1024 * 1024
CHECK_SECONDS = 3.0             # the gate reports a bark up to 2 chunks (2 s) after it was heard
OUT_RATE = 16000                # YAMNet
DOG_SCORE = ('Dog', 'Bark', 'Yip', 'Bow-wow', 'Howl')                       # bark_score_mean / _max
DOG_GROUP = DOG_SCORE + ('Growling', 'Whimper (dog)')                       # never "top other"
BAND_HZ = (400.0, 2500.0)       # the bark detector's own band filter
_saves = 0


def to_16k(chunks: List[np.ndarray], rate: int, seconds: float = CHECK_SECONDS) -> np.ndarray:
    """The last `seconds` of audio as float32 mono 16 kHz."""
    from scipy import signal
    chunks = [c for c in (chunks or []) if c is not None]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    x = np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks])[-int(seconds * rate):]
    if rate != OUT_RATE and len(x):
        g = np.gcd(OUT_RATE, int(rate))
        x = signal.resample_poly(x, OUT_RATE // g, int(rate) // g)
    return np.asarray(x, dtype=np.float32)


def band_filter(x16k: np.ndarray) -> np.ndarray:
    """The bark detector's band filter (4th order Butterworth, 400-2500 Hz)."""
    from scipy.signal import butter, sosfilt
    ny = OUT_RATE / 2.0
    sos = butter(4, [BAND_HZ[0] / ny, min(BAND_HZ[1] / ny, 0.99)], btype='band', output='sos')
    return sosfilt(sos, x16k).astype(np.float32)


class _FromVector:
    """Lets the speak judge's window rule read one already-computed YAMNet answer."""

    def __init__(self, vec, index):
        self.vec, self.index = vec, index

    def window_scores(self, x, names):
        return {n: float(self.vec[self.index[n]]) for n in names if n in self.index}


def score(x16k: np.ndarray, classifier) -> Dict[str, Any]:
    """Every 0.975 s window (hop 0.25 s): the speak judge's pass rule (today's
    verdict, unchanged) and the dog-group scores of the record."""
    from services.media.speak_judge import HOP, WINDOW, score_window
    t0 = time.perf_counter()
    full = hasattr(classifier, 'window_vector')
    wins, dog, other = [], [], []
    for s in range(0, max(1, len(x16k) - WINDOW + 1), HOP):
        seg = x16k[s:s + WINDOW]
        if full:
            vec = classifier.window_vector(seg)
            if getattr(classifier, '_name_index', None) is None:
                classifier._name_index = {n: i for i, n in enumerate(classifier.labels)}
            idx = classifier._name_index
            wins.append(score_window(seg, _FromVector(vec, idx)))
            dog.append(max(float(vec[idx[n]]) for n in DOG_SCORE))
            rest = np.array(vec, dtype=np.float32)
            rest[[idx[n] for n in DOG_GROUP]] = -1.0
            k = int(np.argmax(rest))
            other.append((classifier.labels[k], float(rest[k])))
        else:                                           # a stand-in classifier (tests)
            wins.append(score_window(seg, classifier))
            sc = classifier.window_scores(seg, DOG_SCORE)
            dog.append(max([float(v) for v in sc.values()] or [0.0]))
            other.append((None, None))
    good = [w for w in wins if w['accepted']]
    k = int(np.argmax(dog))
    return {'is_bark': bool(good), 'windows': len(wins), 'bark_windows': len(good),
            'bark_score': round(max(w['bark'] for w in (good or wins)), 3),
            'max_bark': round(max(w['bark'] for w in wins), 3),
            'max_human': round(max(w['human'] for w in wins), 3),
            'bark_score_mean': round(float(np.mean(dog)), 3), 'bark_score_max': round(dog[k], 3),
            'top_other_label': other[k][0],
            'top_other_score': round(other[k][1], 3) if other[k][1] is not None else None,
            'ms': round((time.perf_counter() - t0) * 1000.0, 1)}


def prune(clip_dir: Path, now: float, days: float = CLIP_DAYS, max_bytes: int = CLIP_MAX_BYTES) -> int:
    """Delete clips older than `days`, then the oldest until the folder is under `max_bytes`."""
    gone = 0
    try:
        files = sorted(((p.stat().st_mtime, p.stat().st_size, p) for p in clip_dir.glob('*.wav')), key=lambda t: t[0])
        total = sum(f[1] for f in files)
        for mtime, size, p in files:
            if now - mtime > days * 86400 or total > max_bytes:
                p.unlink(missing_ok=True)
                total -= size
                gone += 1
    except OSError as e:
        logger.warning(f"[BARK-CHECK] prune: {e}")
    return gone


def write_wav(path: Path, x16k: np.ndarray) -> None:
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(OUT_RATE)
        w.writeframes((np.clip(x16k, -1.0, 1.0) * 32767).astype(np.int16).tobytes())


def _save(clip: np.ndarray, rec: Dict[str, Any], clip_dir: Path, now: float) -> None:
    global _saves
    try:
        clip_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(now, timezone.utc).strftime('%Y%m%dT%H%M%S')
        name = f"{stamp}_{'bark' if rec['is_bark'] else 'notbark'}_{rec['max_bark']:.2f}.wav"
        write_wav(clip_dir / name, clip)
        rec['clip'] = name
        with open(clip_dir / 'bark_checks.jsonl', 'a') as f:
            f.write(json.dumps({'time': datetime.fromtimestamp(now, timezone.utc).isoformat(), **rec}) + '\n')
        _saves += 1
        if _saves % 20 == 1:
            prune(clip_dir, now)
    except OSError as e:
        logger.warning(f"[BARK-CHECK] notes not written: {e}")


def check(chunks: List[np.ndarray], rate: int, extra: Optional[Dict[str, Any]] = None,
          classifier=None, mode: Optional[str] = None, clip_dir: Optional[Path] = None,
          now: Optional[float] = None, raw_chunks: Optional[List[np.ndarray]] = None,
          raw_rate: Optional[int] = None, started: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """One gate event. `chunks` is the detector's signal (what is scored);
    `raw_chunks` the same seconds before the gain (what is saved). Returns the
    record with 'drop' (True only in LIVE for a sound that is not a bark), or
    None when off or not possible."""
    mode = mode or read_mode()
    if mode == 'off':
        return None
    now = now if now is not None else time.time()
    try:
        if classifier is None:
            from ai.yamnet_classifier import get_yamnet
            classifier = get_yamnet()
            if not classifier.available():
                return None
        x = to_16k(chunks, rate)
        if len(x) < OUT_RATE // 4:
            return None
        res = score(x, classifier)
    except Exception as e:
        logger.warning(f"[BARK-CHECK] could not score (sound let through): {e}")
        return None
    res['check_mode'] = mode
    res['drop'] = bool(mode == 'live' and not res['is_bark'])
    extra = dict(extra or {})
    peak = float(extra.get('peak_energy') or 0.0)
    res['peak_db'] = round(20 * np.log10(max(peak, 1e-10)), 1)          # as bark_episode's peak_db
    res['mode'] = extra.pop('mode', None) or _robot_mode()
    try:
        from core.audio import own_noise
        res['own_noise'] = own_noise.during(started if started is not None else now - CHECK_SECONDS, now)
    except Exception:
        res['own_noise'] = 'none'
    raw_ok = bool(raw_chunks) and all(c is not None for c in raw_chunks) and len(raw_chunks) == len(chunks)
    clip = to_16k(raw_chunks, raw_rate or rate) if raw_ok else x
    res['clip_signal'] = 'raw_mic' if raw_ok else 'detector'
    res.update(extra)
    _save(clip, res, Path(clip_dir) if clip_dir else CLIP_DIR, now)
    verdict = 'a bark' if res['is_bark'] else 'NOT a bark'
    action = 'dropped' if res['drop'] else ('kept (practice)' if mode == 'practice' and not res['is_bark'] else 'kept')
    logger.info(f"[BARK-CHECK] {mode}: {verdict}, {action} (bark {res['max_bark']:.2f}, voices/music {res['max_human']:.2f}, "
                f"dog group max {res['bark_score_max']:.2f}, other {res['top_other_label']} {res['top_other_score']}, "
                f"own noise {res['own_noise']}, {res['ms']:.0f} ms)")
    return res


def _robot_mode() -> Optional[str]:
    try:
        from core.state import get_state
        return get_state().get_mode().value
    except Exception:
        return None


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


def read_records(clip_dir: Path = CLIP_DIR) -> List[Dict[str, Any]]:
    try:
        return [json.loads(l) for l in open(clip_dir / 'bark_checks.jsonl') if l.strip()]
    except OSError:
        return []


def report(clip_dir: Path = CLIP_DIR) -> str:
    rows = read_records(clip_dir)
    if not rows:
        return "no sounds checked yet"
    barks = [r for r in rows if r['is_bark']]
    return '\n'.join([f"{len(rows)} sounds reported by the gate since {rows[0]['time'][:16]}",
                      f"{len(barks)} were barks, {len(rows) - len(barks)} were not",
                      f"{sum(1 for r in rows if r.get('own_noise', 'none') != 'none')} came while the robot itself made noise",
                      f"{sum(1 for r in rows if r.get('drop'))} were dropped (live)"])


# ------------------------------------------------------------------ test on WAVs

MARKS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
VARIANTS = (('raw', 'mean'), ('raw', 'max'), ('band', 'mean'), ('band', 'max'))
FAR = (('bark_far12', -12.0), ('bark_far24', -24.0))
SILENT_PEAK = 1e-3


def pieces(x: np.ndarray, n: int = int(CHECK_SECONDS * OUT_RATE)) -> List[np.ndarray]:
    """A WAV as the check would get it: 3 s pieces (the last one taken from
    the end). Pieces with nothing in them are left out."""
    if len(x) <= n:
        return [x]
    out = [x[s:s + n] for s in range(0, len(x) - n + 1, n)]
    if len(x) % n:
        out.append(x[-n:])
    loud = [p for p in out if np.abs(p).max() >= SILENT_PEAK]
    return loud or out[:1]


def score_file(x: np.ndarray, classifier) -> Dict[str, Any]:
    """One WAV: for each input (raw, band-filtered) the best piece's
    bark_score_mean and bark_score_max, and today's verdict on the raw input."""
    out = {'today': False}
    for name, fn in (('raw', lambda a: a), ('band', band_filter)):
        res = [score(fn(p), classifier) for p in pieces(x)]
        out[f'{name}_mean'] = max(r['bark_score_mean'] for r in res)
        out[f'{name}_max'] = max(r['bark_score_max'] for r in res)
        if name == 'raw':
            out['today'] = any(r['is_bark'] for r in res)
            k = int(np.argmax([r['bark_score_max'] for r in res]))
            out['top_other_label'], out['top_other_score'] = res[k]['top_other_label'], res[k]['top_other_score']
    return out


def run_test(root: Path, classifier=None, out=print) -> Dict[str, Any]:
    """Every WAV under root/<kind>/ through score(), the code the live check
    runs. Prints the table; writes scores.csv and results.txt into root."""
    import csv
    from ai.yamnet_classifier import read_wav_mono16k
    if classifier is None:
        from ai.yamnet_classifier import get_yamnet
        classifier = get_yamnet()
    root = Path(root)
    rows: List[Dict[str, Any]] = []
    kinds = sorted(d.name for d in root.iterdir() if d.is_dir())
    t0 = time.time()
    for kind in kinds:
        for f in sorted((root / kind).glob('*.wav')):
            try:
                x = read_wav_mono16k(str(f))
            except Exception as e:
                out(f"skipped {f}: {e}")
                continue
            if not len(x):
                continue
            rows.append({'kind': kind, 'file': f.name, **score_file(x, classifier)})
            if kind == 'bark':
                for far_kind, db in FAR:
                    rows.append({'kind': far_kind, 'file': f.name, **score_file(x * (10 ** (db / 20.0)), classifier)})
    cols = ['kind', 'file', 'today', 'raw_mean', 'raw_max', 'band_mean', 'band_max', 'top_other_label', 'top_other_score']
    with open(root / 'scores.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    text = tabulate(rows)
    text.append(f"{len(rows)} items scored in {time.time() - t0:.0f} s. Scores of every file: {root / 'scores.csv'}")
    (root / 'results.txt').write_text('\n'.join(text) + '\n')
    for line in text:
        out(line)
    return {'rows': rows, 'lines': text}


def tabulate(rows: List[Dict[str, Any]]) -> List[str]:
    """Lines of the result table, and the best variant for the goal: at least
    90 % of bark and of bark_far12 found, under 2 % of all other sounds counted."""
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r['kind'], []).append(r)
    bark_kinds = [k for k in ('bark', 'bark_far12', 'bark_far24') if k in by]
    other_kinds = sorted(k for k in by if k not in bark_kinds)
    n_other = sum(len(by[k]) for k in other_kinds)
    lines = [f"Kinds: " + ', '.join(f"{k} {len(by[k])}" for k in bark_kinds + other_kinds),
             "A file longer than 3 s is cut into 3 s pieces; it counts as a bark when any piece passes.", '']

    def row(label, passed):
        found = {k: sum(1 for r in by[k] if passed(r)) for k in by}
        oth = sum(found[k] for k in other_kinds)
        frac = {k: found[k] / len(by[k]) for k in bark_kinds}
        pct = 100.0 * oth / n_other if n_other else 0.0
        ok = all(frac.get(k, 0.0) >= 0.9 for k in ('bark', 'bark_far12') if k in by) and pct < 2.0 and 'bark' in by
        lines.append(f"{label}: " + ', '.join(f"{k} {found[k]}/{len(by[k])}" for k in bark_kinds)
                     + f" | all other sounds {oth}/{n_other} ({pct:.1f}%)" + ('  <- meets the goal' if ok else ''))
        lines.append('    ' + ', '.join(f"{k} {found[k]}/{len(by[k])}" for k in other_kinds))
        return ok, min([frac.get(k, 0.0) for k in ('bark', 'bark_far12') if k in by] or [0.0]), pct

    row("today's rule (raw input)", lambda r: r['today'])
    lines.append('')
    results = []
    for inp, how in VARIANTS:
        for m in MARKS:
            ok, found, pct = row(f"input {'raw' if inp == 'raw' else 'band-filtered'}, score {how}, pass mark {m:.2f}",
                                 lambda r, key=f'{inp}_{how}', m=m: r[key] >= m)
            results.append((ok, found, pct, inp, how, m))
        lines.append('')
    good = [r for r in results if r[0]]
    if good:
        ok, found, pct, inp, how, m = min(good, key=lambda r: (r[2], -r[1]))
        lines.append(f"GOAL MET. Best: input {'raw' if inp == 'raw' else 'band-filtered'}, score {how}, pass mark {m:.2f} "
                     f"(worst of bark / bark_far12 found {100 * found:.0f}%, other sounds counted {pct:.1f}%).")
    else:
        lines.append("GOAL NOT MET by any variant. Trade-off (the variant with the fewest other sounds counted at each level of barks found):")
        for need in (0.95, 0.90, 0.80, 0.70, 0.50):
            c = [r for r in results if r[1] >= need]
            if c:
                ok, found, pct, inp, how, m = min(c, key=lambda r: r[2])
                lines.append(f"  at least {100 * need:.0f}% of bark and bark_far12 found: other sounds counted {pct:.1f}% "
                             f"(input {'raw' if inp == 'raw' else 'band-filtered'}, score {how}, pass mark {m:.2f})")
            else:
                lines.append(f"  at least {100 * need:.0f}% of bark and bark_far12 found: no variant")
    return lines


if __name__ == '__main__':
    import sys
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == 'mode':
        print(f"{SETTING_KEY} = {write_mode(a[1])}")
    elif a == ['report']:
        print(report())
    elif len(a) == 3 and a[0] == 'test' and a[1] == '--dir':
        logging.disable(logging.CRITICAL)
        run_test(Path(a[2]))
    else:
        print(f"{SETTING_KEY} = {read_mode()}   (set with: python -m core.audio.bark_check mode live|practice|off; "
              f"numbers: python -m core.audio.bark_check report; test: python -m core.audio.bark_check test --dir DIR)")
