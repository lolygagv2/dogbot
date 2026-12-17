"""LED cue for network cancel (power-button long press) — 2026-12-17.

The AP voice line was the only feedback for the 5 s hold: silent with the
volume down, and 10-20 s late. The strip now flashes cyan the moment the
cancel is accepted, goes solid cyan when the hotspot is up (warning flash if
it failed), then returns to what it was showing.

Run: env_new/bin/python -m pytest tests/media/test_led_network_cancel.py -v
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from services.media.led import LedService  # noqa: E402


class _Pixels:
    def __init__(self):
        self.frames = []

    def fill(self, rgb):
        self.frames.append(tuple(rgb))

    def show(self):
        pass


class _Led:
    def __init__(self):
        self.pixels = _Pixels()

    def set_solid_color(self, *a, **k):
        return True


def _service(pattern='idle', color=None):
    svc = LedService()
    svc.led = _Led()
    svc.led_initialized = True
    svc.check_blue_led_commands = lambda: None
    started = []
    real = svc.set_pattern

    def spy(name, duration=None, color=None, **kw):
        started.append((name, duration, color))
        return real(name, duration, color, **kw)

    svc.set_pattern = spy
    svc.current_pattern, svc.current_color = pattern, color
    return svc, started


def _stop(svc):
    svc._stop_current_pattern()


def test_begin_flashes_cyan_and_returns_previous():
    svc, started = _service('solid', 'green')
    try:
        assert svc.begin_network_cancel() == ('solid', 'green')
        assert svc.current_pattern == 'network_cancel'
        time.sleep(0.3)
        frames = set(svc.led.pixels.frames)
        assert svc.colors['cyan'] in frames and (0, 0, 0) in frames
    finally:
        _stop(svc)


def test_success_goes_solid_cyan_then_restores():
    svc, started = _service('solid', 'green')
    try:
        prev = svc.begin_network_cancel()
        svc._net_cancel_started -= 10            # min flash already served
        svc.end_network_cancel(True, prev, sleep=lambda s: None)
        assert [s[0] for s in started] == ['network_cancel', 'network_cancel_done', 'solid']
        assert started[-1][2] == 'green'
    finally:
        _stop(svc)


def test_failure_shows_warning_then_restores():
    svc, started = _service('idle')
    try:
        prev = svc.begin_network_cancel()
        svc._net_cancel_started -= 10
        svc.end_network_cancel(False, prev, sleep=lambda s: None)
        assert [s[0] for s in started] == ['network_cancel', 'warning', 'idle']
    finally:
        _stop(svc)


def test_minimum_flash_when_ap_was_already_up():
    svc, started = _service('idle')
    slept = []
    try:
        prev = svc.begin_network_cancel()
        svc.end_network_cancel(True, prev, sleep=slept.append)
        assert 1.5 < slept[0] <= svc.NET_CANCEL_MIN_FLASH_S
    finally:
        _stop(svc)


def test_does_not_take_the_strip_back_from_another_pattern():
    svc, started = _service('idle')
    try:
        prev = svc.begin_network_cancel()
        svc.set_pattern('searching')             # a mode change took over
        svc.end_network_cancel(True, prev, sleep=lambda s: None)
        assert [s[0] for s in started] == ['network_cancel', 'searching']
    finally:
        _stop(svc)


def test_repeat_press_does_not_restore_to_the_cue_itself():
    svc, started = _service('idle')
    try:
        svc.begin_network_cancel()
        assert svc.begin_network_cancel() == ('idle', None)
    finally:
        _stop(svc)
