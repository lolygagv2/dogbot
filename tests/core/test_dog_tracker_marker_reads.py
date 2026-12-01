#!/usr/bin/env python3
"""Marker reads vs. guesses (2026-12-01).

Relay events went out with id_method "qr" for Bezik while he had no marker:
a coat-colour match named him, and the detector recorded every named box as a
marker read. Both dogs are white, so colour must never name a dog, and only a
marker actually read in the frame may feed state.update_aruco_dog().

Standalone, no hardware:  python3 tests/core/test_dog_tracker_marker_reads.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
import core.dog_tracker as dt
import core.state as state_mod
from core.dog_tracker import DogTracker
from core.dog_profile_manager import IdentificationMethod, IdentificationResult

CFG = {'dogs': [{'id': 'elsa', 'marker_id': 315}], 'persistence_seconds': 15}
BOX = [100, 100, 300, 400]


class FakeState:
    def __init__(self):
        self.reads = []

    def update_aruco_dog(self, name):
        self.reads.append(name)


class ColourOnlyProfiles:
    """Profile manager that 'recognises' every box as Bezik by coat colour."""
    def identify_dog(self, bbox=None, frame=None, aruco_id=None, aruco_markers=None):
        return IdentificationResult(dog_name='Bezik', method=IdentificationMethod.COLOR_UNIQUE,
                                    confidence=0.8)


def setup(profile_manager=None):
    fake = FakeState()
    state_mod.get_state = lambda: fake
    t = DogTracker(CFG)
    t._profile_manager = profile_manager
    return t, fake


def test_colour_match_never_names_a_dog_or_counts_as_a_marker_read():
    t, st = setup(ColourOnlyProfiles()); dt.time.time = lambda: 100.0
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = t.process_frame([{"bbox": BOX}], [], frame=frame)
    assert out == {0: 'dog_0'}, out
    assert st.reads == [], st.reads


def test_marker_in_box_is_a_read():
    t, st = setup(); dt.time.time = lambda: 200.0
    out = t.process_frame([{"bbox": BOX}], [(315, 200, 250)])
    assert out == {0: 'elsa'} and st.reads == ['elsa'], (out, st.reads)


def test_single_dog_single_marker_outside_box_is_a_read():
    t, st = setup(); dt.time.time = lambda: 300.0
    out = t.process_frame([{"bbox": BOX}], [(315, 200, 450)])
    assert out == {0: 'elsa'} and st.reads == ['elsa'], (out, st.reads)


def test_persistence_keeps_the_name_but_is_not_a_read():
    t, st = setup(); dt.time.time = lambda: 400.0
    t.process_frame([{"bbox": BOX}], [(315, 200, 250)])
    for i in range(5):
        dt.time.time = lambda i=i: 400.5 + i
        out = t.process_frame([{"bbox": BOX}], [])
        assert out == {0: 'elsa'}, out
    assert st.reads == ['elsa'], st.reads   # only the one real read


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print(f"ok  {name}")
