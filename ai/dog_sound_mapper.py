#!/usr/bin/env python3
"""
ai/dog_sound_mapper.py - YAMNet scores + pitch/duration features -> dog sound label.

Labels (relay `sound_alert`, 2026-12-26): whine, whimper, howl, yelp, growl.
Bark is recognised only so it can be EXCLUDED (bark_episode covers barks).

Why not the YAMNet classes alone: on real recordings the fine dog classes
score low and coarse ones win. Measured 2026-12-26 on public clips: a puppy
whining gives Dog 0.6-0.85 with "Whimper (dog)" 0.06-0.20 and Yip 0.08-0.26;
a howl is tagged "Chicken, rooster" / Goat / "Crying, sobbing" with Dog ~0.
So the mapping is:
  1. evidence that a dog is vocalising = dog context (Dog / Canidae /
     Domestic animals), the fine dog classes (scaled up), and look-alike
     classes YAMNet picks for dog whines and howls (crying, wail, squeal,
     goat, rooster) - those count only when the sound is tonal and neither
     speech nor music dominates;
  2. the type (whine / whimper / howl / yelp / growl) comes from the pitch
     track of the window (how long the voiced run is, how high, how many
     bursts) blended with the fine YAMNet classes.
All weights are module constants. Pure numpy; no model is loaded here.
"""
from typing import Any, Dict, List, Optional

import numpy as np

SAMPLE_RATE = 16000
LABELS = ('whine', 'whimper', 'howl', 'yelp', 'growl')

FRAME = 640            # 40 ms
HOP = 320              # 20 ms
F0_MIN, F0_MAX = 250.0, 2000.0       # dog whine / howl / yelp fundamental
ACF_DIP = 0.2                        # autocorrelation must fall below this before a pitch peak
VOICED_MIN = 0.55                    # normalised autocorrelation peak
ACTIVE_BELOW_PEAK_DB = 18.0          # frame counts as active within this of the loudest
LOW_BAND_HZ = 500.0                  # growl energy sits below this

# YAMNet display names
DOG_CONTEXT = ('Dog', 'Canidae, dogs, wolves')
DOMESTIC = 'Domestic animals, pets'
FINE = {'whimper': 'Whimper (dog)', 'yelp': 'Yip', 'howl': 'Howl', 'growl': 'Growling'}
BARK = ('Bark', 'Bow-wow')
# Classes YAMNet picks for dog whines / howls when it does not say "Dog".
# The human ones count for less: a real baby crying must not read as a
# confident dog sound (ESC-50 crying_baby clips: up to 0.76 at full weight,
# under 0.6 at this one).
LOOKALIKE_ANIMAL = ('Squeal', 'Goat', 'Bleat', 'Crowing, cock-a-doodle-doo', 'Chicken, rooster')
LOOKALIKE_HUMAN = ('Crying, sobbing', 'Baby cry, infant cry', 'Whimper', 'Wail, moan', 'Screaming')
LOOKALIKE_HUMAN_WEIGHT = 0.6
HUMAN_MEDIA = ('Speech', 'Music', 'Singing')
NEEDED = (DOG_CONTEXT + (DOMESTIC,) + tuple(FINE.values()) + BARK + LOOKALIKE_ANIMAL
          + LOOKALIKE_HUMAN + HUMAN_MEDIA)

FINE_SCALE = 2.5       # fine dog classes are under-confident
BARK_MIN = 0.15        # Bark / Bow-wow at or above this, and not below the fine classes -> bark


def _noisy_or(*vals: float) -> float:
    p = 1.0
    for v in vals:
        p *= 1.0 - min(1.0, max(0.0, float(v)))
    return 1.0 - p


def _runs(mask: np.ndarray) -> List[int]:
    """Lengths of the True runs in a boolean array."""
    out, n = [], 0
    for m in mask:
        if m:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def acoustic_features(x: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Dict[str, Any]:
    """Pitch / duration features of one window (float32 mono, any level).

    voiced_s        seconds of frames with a clear pitch in 250-2000 Hz
    longest_run_s   longest unbroken voiced stretch
    bursts          number of voiced stretches of at least 40 ms
    f0_hz           median pitch of the voiced frames (None when unvoiced)
    f0_spread       (p90 - p10) / median of the pitch: 0 = flat tone
    active_s        seconds within 18 dB of the loudest frame
    low_ratio       share of the active frames' energy below 500 Hz
    low_active_s    seconds of active frames dominated by energy below 500 Hz
    """
    x = np.asarray(x, dtype=np.float32)
    empty = {'voiced_s': 0.0, 'longest_run_s': 0.0, 'bursts': 0, 'f0_hz': None, 'f0_spread': 0.0,
             'active_s': 0.0, 'low_ratio': 0.0, 'low_active_s': 0.0}
    if len(x) < FRAME:
        return empty
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    frames = x[idx] - x[idx].mean(axis=1, keepdims=True)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    peak = float(rms.max())
    if peak <= 1e-7:
        return empty
    active = rms >= peak * 10 ** (-ACTIVE_BELOW_PEAK_DB / 20.0)

    win = np.hanning(FRAME).astype(np.float32)
    spec = np.fft.rfft(frames * win, n=2 * FRAME, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2)
    # autocorrelation of each frame (Wiener-Khinchin), normalised by lag 0
    ac = np.fft.irfft(power, axis=1)[:, :FRAME]
    ac0 = np.maximum(ac[:, :1], 1e-12)
    lag_lo = max(2, int(sample_rate / F0_MAX))
    lag_hi = min(FRAME - 1, int(sample_rate / F0_MIN))
    norm = ac[:, :lag_hi + 1] / ac0
    # A pitch peak only counts after the autocorrelation has first dipped
    # (otherwise any smooth, low-passed noise looks "pitched" at the shortest
    # lag: crickets, hiss and hum all did before this check).
    dipped = np.minimum.accumulate(norm, axis=1) < ACF_DIP
    seg = np.where(dipped, norm, -1.0)[:, lag_lo:]
    best = seg.argmax(axis=1)
    strength = seg[np.arange(n), best]
    f0 = sample_rate / (best + lag_lo).astype(np.float64)
    voiced = active & (strength >= VOICED_MIN)

    freqs = np.fft.rfftfreq(2 * FRAME, 1.0 / sample_rate)
    low = power[:, freqs < LOW_BAND_HZ].sum(axis=1)
    total = np.maximum(power.sum(axis=1), 1e-12)
    low_frac = low / total
    hop_s = HOP / float(sample_rate)
    runs = _runs(voiced)
    f0_v = f0[voiced]
    med = float(np.median(f0_v)) if len(f0_v) else None
    spread = float((np.percentile(f0_v, 90) - np.percentile(f0_v, 10)) / med) if len(f0_v) >= 3 else 0.0
    act_energy = float(total[active].sum()) if active.any() else 0.0
    return {
        'voiced_s': round(float(voiced.sum()) * hop_s, 3),
        'longest_run_s': round((max(runs) if runs else 0) * hop_s, 3),
        'bursts': int(sum(1 for r in runs if r >= 2)),
        'f0_hz': round(med, 1) if med else None,
        'f0_spread': round(spread, 3),
        'active_s': round(float(active.sum()) * hop_s, 3),
        'low_ratio': round(float(low[active].sum()) / act_energy, 3) if act_energy > 0 else 0.0,
        'low_active_s': round(float((active & (low_frac >= 0.6)).sum()) * hop_s, 3),
    }


def _ramp(v: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 1.0 if v >= hi else 0.0
    return float(min(1.0, max(0.0, (v - lo) / (hi - lo))))


def shape_scores(feats: Dict[str, Any]) -> Dict[str, float]:
    """How well the window's pitch / duration shape fits each label, 0..1."""
    run, voiced, bursts = feats['longest_run_s'], feats['voiced_s'], feats['bursts']
    f0 = feats['f0_hz'] or 0.0
    high = _ramp(f0, 350.0, 600.0)
    ac = {
        # one long, fairly steady tone that is not very high
        'howl': _ramp(run, 0.45, 0.75) * (1.0 - 0.6 * _ramp(f0, 1100.0, 1800.0)),
        # a sustained high tone
        'whine': _ramp(run, 0.22, 0.40) * high * (1.0 - 0.5 * _ramp(run, 0.55, 0.80)),
        # short, broken, high bursts
        'whimper': high * _ramp(voiced, 0.06, 0.20) * (1.0 - _ramp(run, 0.25, 0.40))
                   * (1.0 if bursts >= 2 else 0.6),
        # a single short high burst
        'yelp': high * _ramp(voiced, 0.04, 0.10) * (1.0 - _ramp(voiced, 0.25, 0.40))
                * (1.0 if bursts <= 1 else 0.5),
        # sustained low rumble with no clear high pitch
        'growl': _ramp(feats['low_active_s'], 0.25, 0.55) * (1.0 - _ramp(voiced, 0.15, 0.35)),
    }
    return ac


def type_scores(feats: Dict[str, Any], fine: Dict[str, float],
                ac: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Shape fit per label plus the fine YAMNet class of that label, 0..1."""
    ac = shape_scores(feats) if ac is None else ac
    hint = {'whine': fine['whimper'], 'whimper': fine['whimper'], 'howl': fine['howl'],
            'yelp': fine['yelp'], 'growl': fine['growl']}
    # the fine class can only add to the shape, never take away from it
    return {k: round(min(1.0, ac[k] + 0.35 * min(1.0, FINE_SCALE * hint[k])), 3) for k in LABELS}


def map_window(scores: Dict[str, float], feats: Dict[str, Any]) -> Dict[str, Any]:
    """One window -> {'label': str|None, 'confidence': float, 'is_bark': bool,
    'candidates': {label: confidence}, 'evidence': {...}}.

    scores: YAMNet display name -> score for the classes in NEEDED (missing = 0).
    label is None when nothing dog-like (other than a bark) was heard.
    """
    g = lambda name: float(scores.get(name, 0.0))   # noqa: E731
    dog = max(max(g(n) for n in DOG_CONTEXT), 0.9 * g(DOMESTIC))
    fine = {k: g(v) for k, v in FINE.items()}
    bark = max(g(n) for n in BARK)
    look = max(max(g(n) for n in LOOKALIKE_ANIMAL),
               LOOKALIKE_HUMAN_WEIGHT * max(g(n) for n in LOOKALIKE_HUMAN))
    human = max(g(n) for n in HUMAN_MEDIA)

    tonal = _ramp(feats['voiced_s'], 0.06, 0.25)
    ac = shape_scores(feats)
    # Does the window have the shape of any of the five sounds? A rumble only
    # counts with some Growling behind it (fans and engines rumble too), a
    # lone short burst only with some Yip behind it (so do clicks and barks).
    shape = max(tonal, ac['whine'], ac['whimper'], ac['howl'],
                ac['yelp'] if fine['yelp'] >= 0.08 else 0.0,
                ac['growl'] if fine['growl'] >= 0.08 else 0.0)

    # A bark: Bark / Bow-wow is present and at least as strong as every fine
    # class, unless one long tone fills the window (a howl that starts with a
    # bark is still a howl).
    is_bark = (bark >= BARK_MIN and bark >= max(fine.values())
               and feats['longest_run_s'] < 0.45)

    e_fine = _noisy_or(*[FINE_SCALE * v for v in fine.values()]) * (0.4 + 0.6 * shape)
    e_dog = dog * shape
    e_look = look * tonal * (1.0 - _ramp(human, 0.3, 0.7))
    evidence = _noisy_or(e_dog, e_fine, e_look)

    types = type_scores(feats, fine, ac)
    candidates = {k: round(evidence * (0.35 + 0.65 * types[k]), 3) for k in LABELS}
    best = max(candidates, key=candidates.get)
    out = {'label': None, 'confidence': 0.0, 'is_bark': bool(is_bark), 'candidates': candidates,
           'evidence': {'dog': round(dog, 3), 'fine': {k: round(v, 3) for k, v in fine.items()},
                        'bark': round(bark, 3), 'lookalike': round(look, 3),
                        'human_media': round(human, 3), 'total': round(evidence, 3)}}
    if not is_bark and types[best] > 0.0 and candidates[best] > 0.0:
        out['label'], out['confidence'] = best, candidates[best]
    return out


def pick_allowed(candidates: Dict[str, float], allowed: Optional[List[str]]) -> Optional[str]:
    """Best label among those the owner asked for (empty / None = all).
    whine and whimper are neighbours: when only one of the two is asked for,
    the other one's score counts for it."""
    c = dict(candidates)
    if allowed:
        want = set(allowed)
        if ('whine' in want) != ('whimper' in want):
            keep = 'whine' if 'whine' in want else 'whimper'
            c[keep] = max(c.get('whine', 0.0), c.get('whimper', 0.0))
        c = {k: v for k, v in c.items() if k in want}
    if not c:
        return None
    return max(c, key=c.get)
