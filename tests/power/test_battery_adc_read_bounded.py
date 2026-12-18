#!/usr/bin/env python3
"""Battery ADC read can never block its caller (2026-12-17).

A single ADS1115 read that never returned froze the relay status thread and,
through the status watchdog, the relay heartbeat loop for 93 minutes. Guards:
a hung ADC costs _read_voltage at most READ_TIMEOUT_S, the getters return the
last known value without touching the ADC while the monitor thread runs, and
reading resumes once the ADC answers.
Standalone: /home/morgan/dogbot/env_new/bin/python tests/power/test_battery_adc_read_bounded.py
"""
import os, sys, threading, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from services.power.battery_monitor import BatteryMonitorService as B


class FakeChannel:
    def __init__(self):
        self.v = 0.25
        self.hang = threading.Event()      # set -> reads block
        self.release = threading.Event()
        self.reads = 0

    @property
    def voltage(self):
        self.reads += 1
        if self.hang.is_set():
            self.release.wait(30)
        return self.v


def make():
    b = B()
    b.READ_TIMEOUT_S = 0.3
    b.calibration_factor = 60.0
    b.channel = FakeChannel()
    b.initialized = True
    return b


def test_normal_read():
    b = make()
    assert abs(b._read_voltage() - 15.0) < 1e-6
    assert b.percentage == B.voltage_to_percentage(15.0) and not b.adc_stalled


def test_hung_read_is_bounded_and_keeps_last_value():
    b = make()
    b._read_voltage()
    b.channel.hang.set()
    t0 = time.time()
    assert abs(b._read_voltage() - 15.0) < 1e-6
    assert time.time() - t0 < 1.0 and b.adc_stalled
    # while the stuck read is in flight no new read is started, and callers return at once
    n = b.channel.reads
    t0 = time.time()
    b._read_voltage()
    assert time.time() - t0 < 0.1 and b.channel.reads == n
    # ADC answers again -> next read is fresh
    b.channel.hang.clear(); b.channel.release.set(); b._adc_worker.join(2)
    b.channel.v = 0.26
    b._read_voltage()
    assert not b.adc_stalled and b.voltage > 15.0


def test_getters_do_not_touch_adc_while_monitoring():
    b = make()
    b._read_voltage()
    b.running = True                       # monitor thread owns the ADC
    b.last_update = 0.0                    # stale on purpose
    b.channel.hang.set()
    n = b.channel.reads
    t0 = time.time()
    pct, volts, status = b.get_percentage(), b.get_voltage(), b.get_status()
    assert time.time() - t0 < 0.1 and b.channel.reads == n
    assert pct == b.percentage and abs(volts - 15.0) < 1e-6 and status
    b.channel.release.set()


def test_getter_reads_when_not_monitoring():
    b = make()
    b.last_update = 0.0
    assert b.get_percentage() == B.voltage_to_percentage(15.0) and b.channel.reads == B.SAMPLES_PER_READ


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
