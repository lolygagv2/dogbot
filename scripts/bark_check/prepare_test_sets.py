#!/usr/bin/env python3
"""
scripts/bark_check/prepare_test_sets.py - builds the folder the bark check's test command reads.

    env_new/bin/python scripts/bark_check/prepare_test_sets.py [--dir /data/eval/bark_test] [--esc50 ZIP_OR_FOLDER]
    env_new/bin/python -m core.audio.bark_check test --dir /data/eval/bark_test

One subfolder per kind of sound, every file 16 kHz mono WAV:
  bark/            saved speak clips that passed; ESC-50 class dog; clips Morgan marked B
  speak_timeout/   saved speak clips where no bark was heard
  own_cue/         the robot's cue words and reward sounds
  own_voice/       every other spoken line of the robot
  own_music/       the first 30 s of each music track, in 3 s pieces
  esc_<class>/     every other ESC-50 class (testing only)
  marked_notbark/  clips Morgan marked N on the listening page
The folder is rebuilt from scratch each time (only folders this script made).

Levels: the robot's own sound files and ESC-50 are clean recordings, not the
robot's microphone; they are used as they are. Clips from /data/media/bark_clips
are the raw microphone, so the detector's gain (in each clip's record) is put
back on, which is the signal the check scores.
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from core.audio import bark_check as bc, own_noise  # noqa: E402

RATE = 16000
MARK = '.made_by_prepare_test_sets'
VOICE = Path('/home/morgan/dogbot/VOICEMP3')
SPEAK = Path('/data/media/speak_clips')


def decode(path: Path, seconds: float = None) -> np.ndarray:
    """Any audio file -> float32 mono 16 kHz (ffmpeg)."""
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-ac', '1', '-ar', str(RATE)]
    if seconds:
        cmd += ['-t', str(seconds)]
    raw = subprocess.run(cmd + ['-f', 's16le', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def put(root: Path, kind: str, name: str, x: np.ndarray) -> None:
    d = root / kind
    if not d.exists():
        d.mkdir(parents=True)
        (d / MARK).touch()
    bc.write_wav(d / f"{name}.wav", x)


def main():
    a = sys.argv[1:]
    root = Path(a[a.index('--dir') + 1]) if '--dir' in a else Path('/data/eval/bark_test')
    esc = Path(a[a.index('--esc50') + 1]) if '--esc50' in a else None
    root.mkdir(parents=True, exist_ok=True)
    for d in root.iterdir():
        if d.is_dir() and (d / MARK).exists():
            shutil.rmtree(d)
    n = {}

    def add(kind, name, x):
        if len(x) >= RATE // 4:
            put(root, kind, name, x)
            n[kind] = n.get(kind, 0) + 1

    # 1. saved speak clips
    for f in sorted(SPEAK.glob('*.wav')):
        kind = 'bark' if '_success_' in f.name else 'speak_timeout' if '_timeout_' in f.name else None
        if kind:
            add(kind, f"speak_{f.stem}", decode(f))
    # 2. the robot's own sounds (each different file once)
    seen = set()
    for base in (VOICE / 'talks', VOICE / 'wimz'):
        for f in sorted(p for p in base.rglob('*') if p.suffix.lower() in ('.mp3', '.wav', '.ogg')):
            h = hashlib.md5(f.read_bytes()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            kind = own_noise.speaker_kind(str(f))
            try:
                add('own_cue' if kind == 'cue' else 'own_voice', f"{f.parent.name}_{f.stem}", decode(f))
            except subprocess.CalledProcessError:
                print(f"could not read {f}")
    for f in sorted(p for p in (VOICE / 'songs').rglob('*') if p.suffix.lower() in ('.mp3', '.wav', '.ogg')):
        h = hashlib.md5(f.read_bytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        try:
            x = decode(f, 30)
        except subprocess.CalledProcessError:
            print(f"could not read {f}")
            continue
        for i in range(0, len(x) - 3 * RATE + 1, 3 * RATE):
            add('own_music', f"{f.stem}_{i // (3 * RATE):02d}", x[i:i + 3 * RATE])
    # 3. ESC-50 (testing only)
    if esc is not None and esc.exists():
        if esc.is_file():
            out = esc.parent / 'unzipped'
            if not out.exists():
                with zipfile.ZipFile(esc) as z:
                    z.extractall(out)
            esc = out
        meta = next(esc.rglob('esc50.csv'))
        audio = meta.parent.parent / 'audio'
        for r in csv.DictReader(open(meta)):
            try:
                x = decode(audio / r['filename'])
            except subprocess.CalledProcessError:
                continue
            add('bark' if r['category'] == 'dog' else f"esc_{r['category']}", f"esc_{Path(r['filename']).stem}", x)
    # 4. clips Morgan marked on the listening page (the newest mark of a clip counts)
    labels = {}
    try:
        for r in csv.DictReader(open(bc.CLIP_DIR / 'labels.csv')):
            labels[r['file']] = r['label']
    except OSError:
        pass
    gains = {r.get('clip'): r for r in bc.read_records()}
    for name, lab in labels.items():
        f = bc.CLIP_DIR / name
        if lab not in ('B', 'N') or not f.is_file():
            continue
        with wave.open(str(f)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        rec = gains.get(name) or {}
        if rec.get('clip_signal') == 'raw_mic' and rec.get('gain'):
            x = np.clip(x * float(rec['gain']), -1.0, 1.0)          # as the detector hears it
        add('bark' if lab == 'B' else 'marked_notbark', f"marked_{Path(name).stem}", x)
    print(f"{root}: " + ', '.join(f"{k} {v}" for k, v in sorted(n.items())))


if __name__ == '__main__':
    main()
