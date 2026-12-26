#!/usr/bin/env python3
"""
Treat dispensing service — NEMA 17 stepper motor + TMC2209 driver

Replaces the old servo-based carousel. Uses UART to configure TMC2209
(current limits, microstepping, StealthChop) then GPIO for STEP/DIR/EN.

Anti-jam: every dispense checks for stall via step count timing.
If resistance is detected, reverses and retries (mimics manual tap-to-clear).
"""

import threading
from collections import deque
import serial
import struct
import time
import logging
from typing import Dict, Any, Optional

import lgpio

from core.bus import get_bus, publish_reward_event
from core.state import get_state
from core.store import get_store
from core.data import get_wimz_store
from config.config_loader import get_config
from config.pins import TreatBotPins


def _note_motor_for_sound_alerts(active: bool) -> None:
    """Tell the sound-alert listener the treat motor is running so it does
    not report the motor as a noise. Never raises, never blocks."""
    try:
        from services.perception.sound_alerts import note_treat_motor
        note_treat_motor(active)
    except Exception:
        pass


# dispense_treat(reason=...) values that come from a command (app / relay /
# connector / agent / schedule / local API), as opposed to an engine reward.
COMMAND_REASONS = frozenset({'manual', 'cloud_command', 'agent', 'connector', 'schedule',
                             'websocket_command', 'connector_trick'})

DISPENSER_STATES = ('ok', 'empty', 'jammed', 'sensor_fault')
TREATS_LOW_AT = 8   # treats_level "low" at or below this estimate


class DispenseResult:
    """What dispense_treat() returns when the beam is the source of truth
    (dispenser_beam_truth_enabled, 2026-12-06).

    Truthiness is the old bool contract — True when a treat came out — so
    every existing `if dispenser.dispense_treat(...)` caller keeps working.
    Fields: confirmed (beam counted >= 1, or assumed), treats_counted (beam
    count this call), assumed (sensor_fault: beam unusable, motor truth),
    dispenser_state (after this call), attempts (motor attempts this call).
    """
    __slots__ = ('success', 'confirmed', 'treats_counted', 'assumed',
                 'dispenser_state', 'attempts')

    def __init__(self, success: bool, confirmed: bool, treats_counted: int,
                 assumed: bool, dispenser_state: str, attempts: int):
        self.success = bool(success)
        self.confirmed = bool(confirmed)
        self.treats_counted = int(treats_counted)
        self.assumed = bool(assumed)
        self.dispenser_state = dispenser_state
        self.attempts = int(attempts)

    def __bool__(self) -> bool:
        return self.success

    def __eq__(self, other):
        if isinstance(other, bool):
            return self.success == other
        if isinstance(other, DispenseResult):
            return self.to_dict() == other.to_dict() and self.success == other.success
        return NotImplemented

    def __hash__(self):
        return hash(self.success)

    def to_dict(self) -> Dict[str, Any]:
        return {'confirmed': self.confirmed, 'treats_counted': self.treats_counted,
                'assumed': self.assumed, 'dispenser_state': self.dispenser_state,
                'attempts': self.attempts}

    def __repr__(self):
        return f"DispenseResult(success={self.success}, {self.to_dict()})"


class DispenserService:
    """
    Treat dispensing service using NEMA 17 stepper + TMC2209 driver.
    Tracks treats dispensed per dog and implements portion control.
    """

    # Beam-truth state (2026-12-06). Class-level defaults so instances built
    # without __init__ (unit tests) behave as before: beam truth off.
    beam_truth_cfg = False
    dispenser_state = 'ok'
    dispenser_state_since = 0.0
    treats_est_remaining = 0
    last_dispense_result = None

    def __init__(self):
        self.bus = get_bus()
        self.state = get_state()
        self.store = get_store()
        self.logger = logging.getLogger('DispenserService')

        # Hardware handles
        self.gpio_chip = None
        self.uart = None
        self.initialized = False

        # GPIO pins
        self.step_pin = TreatBotPins.STEPPER_STEP
        self.dir_pin = TreatBotPins.STEPPER_DIR
        self.en_pin = TreatBotPins.STEPPER_EN
        self.uart_port = TreatBotPins.STEPPER_UART

        # Config from YAML
        robot_config = get_config()
        self.steps_per_slot = robot_config.dispenser.steps_per_slot
        self.step_delay = robot_config.dispenser.step_delay
        self.max_retries = robot_config.dispenser.max_retries
        self.reverse_steps = robot_config.dispenser.reverse_steps
        self.irun = robot_config.dispenser.irun
        self.ihold = robot_config.dispenser.ihold
        self.microstepping = robot_config.dispenser.microstepping
        self.sgthrs = getattr(robot_config.dispenser, 'sgthrs', 50)
        # TMC2209 chopper mode: "stealthchop" (default, quiet, ~50-70% torque)
        # or "spreadcycle" (audible whine, full rated torque). Per-robot opt-in.
        self.chopper_mode = (getattr(robot_config.dispenser, 'chopper_mode', None)
                             or 'stealthchop').lower()

        # Direction constants. Polarity is normally handled by the TMC2209 shaft
        # bit (shaft_invert). direction_invert swaps the DIR pin levels instead,
        # for driver boards where the shaft bit reads back set but does not
        # reverse the motor (treatbot2, 2026-12-13). Default off = unchanged.
        self.CW = 1   # Clockwise = dispense direction
        self.CCW = 0   # Counter-clockwise = reverse/unjam
        if getattr(robot_config.dispenser, 'direction_invert', False):
            self.CW, self.CCW = 0, 1
        self.shaft_invert = robot_config.dispenser.shaft_invert

        # IR through-beam dispense confirmation (spec dispensed_confirmed).
        # Config-gated: beam_enabled=false until the sensor is physically wired.
        self.beam_enabled = robot_config.dispenser.beam_enabled
        self.beam_pin = robot_config.dispenser.beam_pin
        self.beam_timeout_s = robot_config.dispenser.beam_timeout_s
        self.beam_active_low = robot_config.dispenser.beam_active_low
        # Beam is the source of truth (read once, here). Inactive whenever the
        # beam itself is disabled — see beam_truth_active.
        self.beam_truth_cfg = bool(getattr(robot_config.dispenser,
                                           'dispenser_beam_truth_enabled', True))
        self._beam_callback = None
        self._last_beam_break_mono = 0.0  # monotonic ts of most recent beam break
        # DISPENSE-VERIFY: every break timestamped for windowed counting.
        # ~20ms debounce merges flickers from a single tumbling treat; two
        # stacked treats arrive further apart and count as 2.
        self._beam_breaks = deque(maxlen=256)  # monotonic timestamps
        self.BEAM_DEBOUNCE_S = 0.020
        self.COUNT_WINDOW_S = 6.0     # count window after rotation completes
        self.DISPENSE_CAP = 2         # max treats credited per normal dispense
        self.ANTIJAM_CAP = 6          # max treats credited per anti-jam run
        self.BEAM_HISTORY_N = 4       # dispenses remembered for the miss tracker
        self.BEAM_SUSPECT_MISSES = 3  # misses within history -> beam suspect
        # Sticky failure state — set when the full retry ladder yields zero
        # treats. Cleared by: service restart, treat-counter update/reset, or
        # any later beam-confirmed dispense. Surfaced via get_status().
        self.empty_or_jammed = False
        self.last_unjam_count = 0  # treats beam-counted by last manual unjam

        # BEAM HEALTH. A misaligned/blocked beam silently turns every dispense
        # into three (retry ladder re-rotates on every miss) — the "multiple
        # treats come out quickly" complaint. Two guards:
        #  - level check: beam reads "broken" at rest -> blocked/misaligned/
        #    dead receiver; that dispense runs ONE rotation on motor truth.
        #  - miss tracker: when most recent first rotations went unconfirmed
        #    the beam is suspect -> no auto re-dispense until it confirms a
        #    treat again or calibration passes.
        self._beam_history = deque(maxlen=self.BEAM_HISTORY_N)  # True = first rotation confirmed
        self.beam_suspect = False
        self.beam_blocked_at_rest = False
        self.last_beam_check = None       # dict from check_beam()
        self.last_beam_calibration = None # dict from calibrate_beam()
        self.dispense_started_mono = 0.0  # when the in-flight dispense began
        # Dog Identity v1 (set by services/media/treat_evidence.py when the
        # feature is on): beam-break listener and fire_mono -> evidence_id.
        self._beam_listener = None
        self._frame_feed_listener = None    # Frame Feed v1 treat burst (queues a note, returns)
        self._evidence_lookup = None

        # Last spec dispense_log id + confirmation — read by callers linking
        # training_attempt (spec §6: reward_dispensed reads dispensed_confirmed
        # when the beam is present, motor completion otherwise)
        self.last_wimz_dispense_id = None
        self.last_dispense_confirmed = 0

        # Dispensing state
        self.treats_dispensed_today = 0
        self.last_dispense_time = 0.0       # wall-clock — for status/display
        self.last_dispense_mono = 0.0       # monotonic — for elapsed gates (battery idle check)
        self.min_dispense_interval = 0.0
        self.daily_limit = 300
        self.last_refusal: Optional[Dict[str, Any]] = None  # see _refuse()

        # Per-dog tracking
        self.dog_treat_counts = {}
        self.dog_cooldowns = {}

        # Treat counter — persisted to SQLite.
        # Counts UP from zero ("treats given"), measured against carousel
        # capacity. The old scheme stored "treats remaining" and decremented
        # it, which drifted negative whenever the user refilled without
        # re-declaring a count (tb2 was sitting at -7) and then republished
        # treats_empty on every subsequent dispense. Counting up makes the
        # negative case structurally impossible instead of merely clamped.
        self.DEFAULT_CAPACITY = 44  # full carousel, one treat per slot
        self.treats_given = 0
        self.treat_capacity = self.DEFAULT_CAPACITY
        self.treats_dispensed_session = 0
        self._empty_published = False
        self._load_treat_counter()
        self.last_dispense_result = None
        if self.beam_truth_cfg:
            self._load_dispenser_state()

        # Thread safety
        self._dispense_lock = threading.Lock()
        self._refill_active = False
        self._refill_stop_requested = False
        # Double-tap cancel: a second dispense request while one is in
        # flight aborts the retry ladder and skips the anti-jam procedure.
        # For when the operator already knows the carousel is empty.
        self._dispense_active = False
        self._cancel_dispense = False

    # =========================================================================
    # TMC2209 UART
    # =========================================================================

    def _tmc_crc(self, data):
        """Calculate TMC2209 CRC8"""
        crc = 0
        for byte in data:
            for _ in range(8):
                if (crc >> 7) ^ (byte & 0x01):
                    crc = ((crc << 1) ^ 0x07) & 0xFF
                else:
                    crc = (crc << 1) & 0xFF
                byte >>= 1
        return crc

    def _tmc_write(self, reg, value):
        """Write 32-bit value to TMC2209 register"""
        if self.uart is None:
            return
        datagram = bytes([0x05, 0x00, reg | 0x80]) + struct.pack('>I', value)
        datagram += bytes([self._tmc_crc(datagram)])
        self.uart.write(datagram)
        time.sleep(0.005)
        self.uart.reset_input_buffer()

    def _tmc_read(self, reg):
        """Read 32-bit value from TMC2209 register"""
        if self.uart is None:
            return None
        self.uart.reset_input_buffer()
        datagram = bytes([0x05, 0x00, reg])
        datagram += bytes([self._tmc_crc(datagram)])
        self.uart.write(datagram)
        time.sleep(0.01)
        response = self.uart.read(12)
        if len(response) >= 12:
            return struct.unpack('>I', response[7:11])[0]
        return None

    def _configure_tmc(self):
        """Configure TMC2209 for safe carousel operation with StallGuard"""
        # MRES lookup: microstepping → register value
        mres_map = {256: 0, 128: 1, 64: 2, 32: 3, 16: 4, 8: 5, 4: 6, 2: 7, 1: 8}
        mres = mres_map.get(self.microstepping, 5)

        # GCONF: I_scale_analog=1 (bit 0), mstep_reg_select=1 (bit 7), shaft bit (bit 4) for polarity
        # bit 2 (en_spreadcycle): 0 = stealthChop (quiet, ~50-70% torque)
        #                        1 = spreadCycle (audible, full rated torque)
        shaft_bit = (1 << 4) if self.shaft_invert else 0
        spreadcycle_bit = (1 << 2) if self.chopper_mode == 'spreadcycle' else 0
        self._tmc_write(0x00, 0x00000081 | shaft_bit | spreadcycle_bit)

        # IHOLD_IRUN: configured current with gradual ramp-down
        ihold_irun = (6 << 16) | (self.irun << 8) | self.ihold
        self._tmc_write(0x10, ihold_irun)

        # CHOPCONF: configured microstepping, vsense=0 (high current range)
        chopconf = (mres << 24) | 0x00000053
        self._tmc_write(0x6C, chopconf)

        # TPOWERDOWN: time before current drops to IHOLD
        self._tmc_write(0x11, 20)

        # SGTHRS: StallGuard sensitivity (0-255, higher = more sensitive)
        self._tmc_write(0x40, self.sgthrs)

        # TCOOLTHRS: velocity threshold for StallGuard activation
        # Set very high so StallGuard is active even at our low speed (~3 RPM)
        self._tmc_write(0x14, 0xFFFFF)

        self.logger.info(
            f"TMC2209 configured: IRUN={self.irun}, IHOLD={self.ihold}, "
            f"{self.microstepping}x microstep, vsense=0, SGTHRS={self.sgthrs}, "
            f"chopper={self.chopper_mode}"
        )

    # =========================================================================
    # GPIO MOTOR CONTROL
    # =========================================================================

    def _enable_motor(self):
        """Enable TMC2209 (EN LOW)"""
        _note_motor_for_sound_alerts(True)
        lgpio.gpio_write(self.gpio_chip, self.en_pin, 0)
        time.sleep(0.05)

    def _disable_motor(self):
        """Disable TMC2209 (EN HIGH) — motor free-spins"""
        lgpio.gpio_write(self.gpio_chip, self.en_pin, 1)
        _note_motor_for_sound_alerts(False)

    def _step(self, steps, direction, delay=None):
        """
        Step the motor. Only checks _abort flag (set by emergency_stop).
        _refill_stop_requested is checked separately by refill code.
        """
        if delay is None:
            delay = self.step_delay

        lgpio.gpio_write(self.gpio_chip, self.dir_pin, direction)
        time.sleep(0.001)

        for i in range(steps):
            if self._abort:
                return False
            lgpio.gpio_write(self.gpio_chip, self.step_pin, 1)
            time.sleep(delay)
            lgpio.gpio_write(self.gpio_chip, self.step_pin, 0)
            time.sleep(delay)

        return True

    # =========================================================================
    # INITIALIZATION
    # =========================================================================

    def initialize(self) -> bool:
        """Initialize UART + GPIO for stepper dispenser"""
        if self.initialized:
            return True

        try:
            # Open UART to TMC2209
            try:
                self.uart = serial.Serial(
                    port=self.uart_port,
                    baudrate=115200,
                    timeout=0.2
                )
                self.uart.reset_input_buffer()
                self.logger.info(f"TMC2209 UART opened: {self.uart_port}")
            except Exception as e:
                self.logger.warning(f"TMC2209 UART failed (will run without current config): {e}")
                self.uart = None

            # Configure TMC2209 via UART BEFORE enabling motor
            if self.uart:
                # Verify chip responds
                ioin = self._tmc_read(0x06)
                if ioin is not None:
                    version = (ioin >> 24) & 0xFF
                    self.logger.info(f"TMC2209 detected: version=0x{version:02X}")
                    self._configure_tmc()
                else:
                    self.logger.warning("TMC2209 not responding on UART — using hardware defaults")

            # Initialize GPIO
            self.gpio_chip = lgpio.gpiochip_open(0)
            lgpio.gpio_claim_output(self.gpio_chip, self.step_pin)
            lgpio.gpio_claim_output(self.gpio_chip, self.dir_pin)
            lgpio.gpio_claim_output(self.gpio_chip, self.en_pin)

            # Start disabled
            lgpio.gpio_write(self.gpio_chip, self.en_pin, 1)
            lgpio.gpio_write(self.gpio_chip, self.step_pin, 0)
            lgpio.gpio_write(self.gpio_chip, self.dir_pin, self.CW)

            # Through-beam sensor: persistent edge alert; the callback just
            # timestamps the latest beam break (dispense logic compares it
            # against the fire time).
            if self.beam_enabled:
                try:
                    edge = lgpio.FALLING_EDGE if self.beam_active_low else lgpio.RISING_EDGE
                    lgpio.gpio_claim_alert(self.gpio_chip, self.beam_pin, edge,
                                           lgpio.SET_PULL_UP)
                    self._beam_callback = lgpio.callback(
                        self.gpio_chip, self.beam_pin, edge, self._on_beam_edge)
                    self.logger.info(f"Through-beam sensor armed on GPIO{self.beam_pin} "
                                     f"(active_{'low' if self.beam_active_low else 'high'})")
                    chk = self.check_beam()
                    if chk.get('blocked_at_rest'):
                        self.logger.warning(
                            f"Through-beam reads BROKEN at rest on GPIO{self.beam_pin} "
                            "— receiver blocked, misaligned, or dead. Dispenses fall "
                            "back to motor truth until it clears (POST /treat/beam/calibrate).")
                except Exception as e:
                    self.logger.error(f"Through-beam init failed (continuing unconfirmed): {e}")
                    self.beam_enabled = False
                if self.beam_truth_active:
                    # Motor is still (EN high above): 2.0 s idle beam check
                    self._beam_start_check(duration_s=2.0)

            self.initialized = True
            self.logger.info(
                f"Stepper dispenser initialized: "
                f"STEP=GPIO{self.step_pin}, DIR=GPIO{self.dir_pin}, EN=GPIO{self.en_pin}, "
                f"{self.steps_per_slot} steps/slot"
            )
            return True

        except Exception as e:
            self.logger.error(f"Dispenser initialization error: {e}")
            return False

    # =========================================================================
    # DISPENSING
    # =========================================================================

    # Max time for a single dispense
    DISPENSE_TIMEOUT = 10.0

    # Abort flag — set by emergency_stop() to cancel any in-progress operation
    _abort = False

    def emergency_stop(self):
        """Immediately stop all motor activity. Called from any thread."""
        self._abort = True
        self._refill_stop_requested = True
        self._disable_motor()
        self.logger.warning("EMERGENCY STOP — motor disabled")

    # =========================================================================
    # THROUGH-BEAM CONFIRMATION + TMC DIAGNOSTICS (BEAM work item)
    # =========================================================================

    def _on_beam_edge(self, chip, gpio, level, timestamp):
        """lgpio alert callback — timestamp the beam break (treat ejected)."""
        now = time.monotonic()
        self._last_beam_break_mono = now
        self._beam_breaks.append(now)
        # Dog Identity v1: evidence stills take their time zero from here.
        # None unless the feature is on; the listener only queues a note.
        listener = self._beam_listener
        if listener is not None:
            try:
                listener(now)
            except Exception:
                pass
        ff_listener = self._frame_feed_listener
        if ff_listener is not None:
            try:
                ff_listener(self, now)
            except Exception:
                pass

    def _count_breaks_since(self, start_mono: float) -> int:
        """Debounced count of beam breaks after start_mono (20ms merge)."""
        count = 0
        last_counted = None
        for ts in list(self._beam_breaks):
            if ts <= start_mono:
                continue
            if last_counted is None or (ts - last_counted) > self.BEAM_DEBOUNCE_S:
                count += 1
                last_counted = ts
        return count

    def _count_beam_window(self, fire_mono: float, cap: int) -> tuple:
        """Count treats crossing the beam after fire_mono (DISPENSE-VERIFY).

        The window runs until COUNT_WINDOW_S after the rotation has finished
        (i.e. after this call starts), finalizing early once `cap` treats are
        counted — nothing more to learn. Breaks <20ms apart merge into one
        treat (single tumble); stacked-but-separate treats count individually.

        Returns (counted 0..cap, first_latency_ms or None, overage 0/1).
        With no beam sensor configured: (0, None, 0) — never fake a confirm.
        """
        if not self.beam_enabled:
            return 0, None, 0
        deadline = time.monotonic() + self.COUNT_WINDOW_S
        while time.monotonic() < deadline:
            if self._count_breaks_since(fire_mono) >= cap:
                break
            time.sleep(0.02)
        # small settle so a break racing the deadline still lands
        time.sleep(0.05)
        raw = self._count_breaks_since(fire_mono)
        first = next((ts for ts in list(self._beam_breaks) if ts > fire_mono), None)
        latency_ms = int((first - fire_mono) * 1000) if first is not None else None
        overage = 1 if raw > cap else 0
        if overage:
            self.logger.warning(
                f"Beam counted {raw} breaks (cap {cap}) — treat counter likely "
                f"stale or treats crumbling; crediting {cap}")
        return min(raw, cap), latency_ms, overage

    # ── Beam health / calibration ──────────────────────────────────────

    def read_beam_level(self) -> Optional[int]:
        """Raw receiver level (1/0), or None when no beam / GPIO not open."""
        if not self.beam_enabled or self.gpio_chip is None:
            return None
        try:
            return int(lgpio.gpio_read(self.gpio_chip, self.beam_pin))
        except Exception as e:
            self.logger.debug(f"beam read failed: {e}")
            return None

    def beam_is_broken(self, level: Optional[int] = None) -> Optional[bool]:
        """True when the receiver reports the beam interrupted right now."""
        if level is None:
            level = self.read_beam_level()
        if level is None:
            return None
        return (level == 0) if self.beam_active_low else (level == 1)

    def _beam_miss_count(self) -> int:
        return sum(1 for ok in self._beam_history if not ok)

    def _record_beam_outcome(self, first_rotation_confirmed: bool) -> None:
        """Feed the miss tracker after a normal (non-degraded) dispense."""
        self._beam_history.append(bool(first_rotation_confirmed))
        misses = self._beam_miss_count()
        if first_rotation_confirmed:
            if self.beam_suspect:
                self.logger.info("Beam confirmed a treat on the first rotation — "
                                 "clearing beam_suspect")
            self.beam_suspect = False
        elif (not self.beam_suspect
              and len(self._beam_history) >= self.BEAM_SUSPECT_MISSES
              and misses >= self.BEAM_SUSPECT_MISSES):
            self.beam_suspect = True
            self.logger.warning(
                f"BEAM SUSPECT: {misses} of the last {len(self._beam_history)} "
                "dispenses needed retries — sensor likely misaligned. Auto "
                "re-dispense disabled (one rotation per request) until the beam "
                "confirms a treat or POST /treat/beam/calibrate passes.")

    def check_beam(self, samples: int = 10, interval_s: float = 0.02) -> Dict[str, Any]:
        """Instant beam health: sample the receiver at rest.

        Verdicts: 'ok' (beam locked), 'blocked_at_rest' (reads broken —
        treat lodged in the chute, misaligned, or dead receiver), 'flicker'
        (level unstable at rest — marginal alignment), 'disabled', 'unavailable'.
        Never moves the motor.
        """
        result: Dict[str, Any] = {
            'beam_enabled': self.beam_enabled,
            'pin': self.beam_pin,
            'active_low': self.beam_active_low,
            'level': None,
            'blocked_at_rest': False,
            'flicker': False,
            'verdict': 'disabled' if not self.beam_enabled else 'unavailable',
            'checked_at': time.time(),
        }
        if not self.beam_enabled:
            self.last_beam_check = result
            return result
        levels = []
        for _ in range(max(1, samples)):
            lv = self.read_beam_level()
            if lv is None:
                break
            levels.append(lv)
            time.sleep(interval_s)
        if not levels:
            self.last_beam_check = result
            return result
        broken = [self.beam_is_broken(lv) for lv in levels]
        result['level'] = levels[-1]
        result['flicker'] = len(set(levels)) > 1
        result['blocked_at_rest'] = all(broken)
        if result['blocked_at_rest']:
            result['verdict'] = 'blocked_at_rest'
        elif result['flicker']:
            result['verdict'] = 'flicker'
        else:
            result['verdict'] = 'ok'
        self.beam_blocked_at_rest = result['blocked_at_rest']
        self.last_beam_check = result
        return result

    # ── Beam truth: dispenser_state (2026-12-06) ──────────────────────

    @property
    def beam_truth_active(self) -> bool:
        """Config switch on AND a beam to be truthful with."""
        return bool(self.beam_truth_cfg and self.beam_enabled)

    def _load_dispenser_state(self) -> None:
        """dispenser_state / dispenser_state_since / treats_est_remaining from
        the settings table (same store as treats_given). Survives restarts."""
        try:
            st = self.store.get_setting('dispenser_state')
            self.dispenser_state = st if st in DISPENSER_STATES else 'ok'
            since = self.store.get_setting('dispenser_state_since')
            self.dispenser_state_since = float(since) if since else time.time()
            est = self.store.get_setting('treats_est_remaining')
            self.treats_est_remaining = (max(0, int(est)) if est is not None
                                         else max(0, int(self.treat_capacity)))
            if st is None:
                self._save_dispenser_state()
        except Exception as e:
            self.logger.warning(f"dispenser_state load failed ({e}) — defaulting to ok")
            self.dispenser_state = 'ok'
            self.dispenser_state_since = time.time()
            self.treats_est_remaining = max(0, int(self.treat_capacity))
        self.empty_or_jammed = self.dispenser_state in ('empty', 'jammed')
        self.logger.info(
            f"Dispenser state loaded: {self.dispenser_state} since "
            f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(self.dispenser_state_since))}, "
            f"~{self.treats_est_remaining} treats estimated")

    def _save_dispenser_state(self) -> None:
        self.store.set_setting('dispenser_state', self.dispenser_state)
        self.store.set_setting('dispenser_state_since', str(int(self.dispenser_state_since)))
        self.store.set_setting('treats_est_remaining', str(int(self.treats_est_remaining)))

    def _set_est_remaining(self, value: int) -> None:
        self.treats_est_remaining = max(0, int(value))
        self.store.set_setting('treats_est_remaining', str(self.treats_est_remaining))

    def _set_dispenser_state(self, new_state: str) -> bool:
        """Persist a state change and push a status update. Returns True when
        the state actually changed."""
        if new_state == self.dispenser_state:
            return False
        old = self.dispenser_state
        self.dispenser_state = new_state
        self.dispenser_state_since = time.time()
        self.empty_or_jammed = new_state in ('empty', 'jammed')
        self._save_dispenser_state()
        self.logger.info(f"DISPENSER STATE: {old} -> {new_state}")
        self._notify_status_change()
        return True

    def _notify_status_change(self) -> None:
        """Send a status update now (relay outbox `status` row) — off-thread so
        a dispense never waits on the event service."""
        def _push():
            try:
                # Only once main has created the service (a state set during
                # dispenser start-up must not construct it from this thread;
                # its first periodic status carries the state anyway).
                import services.cloud.behavior_events as be
                if be._instance is not None:
                    be._instance.emit_status_now()
            except Exception as e:
                self.logger.debug(f"status push on dispenser_state change failed: {e}")
        threading.Thread(target=_push, daemon=True, name="DispenserStatusPush").start()

    def treats_level(self) -> str:
        if self.dispenser_state in ('empty', 'jammed'):
            return 'empty'
        if self.treats_est_remaining <= TREATS_LOW_AT:
            return 'low'
        return 'ok'

    def dispenser_status_fields(self) -> Dict[str, Any]:
        """The three status keys (relay status + local API). Empty when beam
        truth is off, so the payloads are exactly as before."""
        if not self.beam_truth_active:
            return {}
        return {'dispenser_state': self.dispenser_state,
                'treats_level': self.treats_level(),
                'dispenser_state_since': int(self.dispenser_state_since)}

    def _beam_start_check(self, duration_s: float = 2.0) -> None:
        """Service start, motor still: a beam reading "treat passing" for the
        whole window is a sensor fault (blocked / misaligned / dead receiver).
        A passing check clears a saved sensor_fault."""
        deadline = time.monotonic() + duration_s
        samples, blocked = 0, True
        while True:
            b = self.beam_is_broken()
            samples += 1
            if b is not True:
                blocked = False
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        if blocked and samples > 0:
            self.logger.error("DISPENSER BEAM FAULT: beam reads blocked at idle")
            self._set_dispenser_state('sensor_fault')
        elif self.dispenser_state == 'sensor_fault':
            self.logger.info("DISPENSER BEAM OK at start — clearing sensor_fault")
            self._set_dispenser_state('ok')

    def _apply_treats_seen(self, counted: int, start_state: str) -> None:
        """T-A / T-B: the beam saw `counted` >= 1 treats. treats_given is
        credited by the caller (once per treat)."""
        if counted < 1 or start_state == 'sensor_fault':
            return
        if start_state in ('empty', 'jammed'):
            minutes = (time.time() - self.dispenser_state_since) / 60.0
            self._set_est_remaining(self.treat_capacity - counted)
            self.logger.info(
                f"DISPENSER REFILLED: treat seen after {start_state} ({minutes:.0f} min)")
            self._set_dispenser_state('ok')
            return
        est = self.treats_est_remaining - counted
        if est < 0:
            est = self.treat_capacity - counted
            self.logger.info("DISPENSER REFILL ASSUMED: estimate was 0 and a treat was seen")
        self._set_est_remaining(est)

    def get_beam_status(self) -> Dict[str, Any]:
        """Live beam view for GET /treat/beam/status (no motor movement)."""
        chk = self.check_beam(samples=5)
        now = time.monotonic()
        last_break_age = (now - self._last_beam_break_mono) if self._last_beam_break_mono else None
        return {
            **chk,
            'beam_suspect': self.beam_suspect,
            'recent_first_rotation_misses': self._beam_miss_count(),
            'recent_dispenses_tracked': len(self._beam_history),
            'last_break_age_s': round(last_break_age, 1) if last_break_age is not None else None,
            'total_breaks_seen': len(self._beam_breaks),
            'last_calibration': self.last_beam_calibration,
            'empty_or_jammed': self.empty_or_jammed,
            'dispensing': self._dispense_active,
        }

    def calibrate_beam(self, rotate: bool = True) -> Dict[str, Any]:
        """Beam alignment check: sample at rest, then (optionally) advance one
        slot and watch for the break. Credits any treat that falls like a
        manual dispense so counters stay honest.

        Verdicts:
          ok                 — rest level locked, treat broke the beam
          blocked_at_rest    — reads broken before moving (clear chute / align)
          no_break_detected  — motor ran, nothing crossed: carousel empty on
                               that slot OR receiver not seeing the emitter
          rest_only_ok       — rotate=False and the rest level is locked
          disabled/unavailable
        A passing calibration clears beam_suspect.
        """
        acquired = self._dispense_lock.acquire(timeout=self.DISPENSE_TIMEOUT + 2)
        if not acquired:
            return {'verdict': 'busy', 'message': 'dispenser busy'}
        try:
            report: Dict[str, Any] = {'started_at': time.time(), 'rotated': False}
            rest = self.check_beam(samples=25, interval_s=0.02)
            report['rest'] = rest
            if rest['verdict'] in ('disabled', 'unavailable'):
                report['verdict'] = rest['verdict']
                report['message'] = 'beam sensor not enabled or GPIO unavailable'
                self.last_beam_calibration = report
                return report
            if rest['blocked_at_rest']:
                report['verdict'] = 'blocked_at_rest'
                report['message'] = (
                    f"GPIO{self.beam_pin} reads broken with nothing moving: "
                    "treat lodged in chute, receiver misaligned (<10° cone), or "
                    "receiver dead. Fix before trusting the beam.")
                self.last_beam_calibration = report
                return report
            if not rotate:
                report['verdict'] = 'rest_only_ok'
                report['message'] = 'beam locked at rest (no rotation requested)'
                self.last_beam_calibration = report
                return report
            if not self.initialized and not self.initialize():
                report['verdict'] = 'unavailable'
                report['message'] = 'dispenser failed to initialize'
                self.last_beam_calibration = report
                return report

            fire = time.monotonic()
            self._dispense_active = True
            self.dispense_started_mono = fire
            try:
                motor_ok = self._rotate_carousel()
                counted, latency_ms, overage = self._count_beam_window(fire, self.DISPENSE_CAP)
            finally:
                self._dispense_active = False
            report.update({'rotated': True, 'motor_ok': motor_ok,
                           'treats_counted': counted, 'first_break_ms': latency_ms,
                           'flicker_at_rest': rest['flicker']})
            if counted > 0:
                self.treats_dispensed_today += counted
                self.last_dispense_time = time.time()
                self.last_dispense_mono = time.monotonic()
                for _ in range(counted):
                    self._increment_treat_counter()
                if self.beam_truth_active:
                    self._apply_treats_seen(counted, self.dispenser_state)
                self.empty_or_jammed = False
                self.beam_suspect = False
                self._beam_history.clear()
                report['verdict'] = 'ok'
                report['message'] = (
                    f"beam locked at rest and broke {latency_ms} ms after the "
                    f"slot advanced ({counted} treat(s) counted)")
                if rest['flicker']:
                    report['verdict'] = 'ok_marginal'
                    report['message'] += '; level flickered at rest — alignment marginal'
            elif not motor_ok:
                report['verdict'] = 'motor_fault'
                report['message'] = 'carousel rotation failed — see TMC2209 diagnostics'
            else:
                report['verdict'] = 'no_break_detected'
                report['message'] = (
                    "slot advanced but nothing crossed the beam: either that slot was "
                    "empty (check the chute — did a treat fall?) or the receiver is "
                    "not seeing the emitter. If a treat DID fall, realign the pair.")
            try:
                get_wimz_store().log_dispense(
                    None, trigger='manual_pilot',
                    dispensed_confirmed=1 if counted else 0,
                    confirm_latency_ms=latency_ms,
                    dispensed_count=counted, attempts=1, overage=overage)
            except Exception as e:
                self.logger.warning(f"wimz calibrate log failed: {e}")
            self.logger.info(f"BEAM CALIBRATE: {report['verdict']} — {report['message']}")
            self.last_beam_calibration = report
            return report
        finally:
            self._dispense_lock.release()

    # TMC2209 DRV_STATUS (0x6F) bit map, per datasheet section 5.5. The
    # previous mapping was wrong in three places: bit 31 is stst (STANDSTILL),
    # not a stall; bits 26/25 are s2gb/s2ga (short to ground), not the overtemp
    # pair. Because _check_tmc_diagnostics() runs *after* a rotation finishes,
    # the motor is stopped by definition and bit 31 was always set — so the
    # anti-jam wiggle fired on every dispense the beam did not confirm.
    DRV_STATUS_BITS = {
        'standstill':        31,  # stst  — normal when idle, NOT a fault
        'open_b':            30,  # olb
        'open_a':            29,  # ola
        'short_supply_b':    28,  # s2vsb
        'short_supply_a':    27,  # s2vsa
        'short_ground_b':    26,  # s2gb
        'short_ground_a':    25,  # s2ga
        'overtemp_shutdown': 24,  # ot
        'overtemp_warning':  23,  # otpw
    }

    # Real faults worth reporting. Excludes standstill (not a fault) and the
    # open-load bits: the datasheet only qualifies ola/olb while the motor is
    # driving at speed, and this read happens once the rotation has stopped.
    DRV_STATUS_FAULTS = ('short_supply_a', 'short_supply_b',
                         'short_ground_a', 'short_ground_b',
                         'overtemp_shutdown', 'overtemp_warning')

    def _refuse(self, code: str, reason: Optional[str], **extra) -> Dict[str, Any]:
        """Record why the last dispense was refused, in the wire shape the
        app shows (relay brief 2026-11-09 §5): treat_cap_reached {used, cap,
        resets_at} | treat_rate | treat_window_closed. Read by /treat/dispense,
        the relay command path and the v2 tool dispatcher."""
        from services.reward.treat_policy import get_treat_policy
        try:
            resets_at = get_treat_policy().resets_at_iso()
        except Exception:
            resets_at = None
        cap = self.daily_limit
        used = self.treats_dispensed_today
        if code == 'treat_cap_reached':
            msg = f"Daily treat limit reached ({used}/{cap}). Resets at midnight."
        elif code == 'treat_rate':
            msg = "Treats are coming too fast — try again in a bit."
        elif code == 'treat_window_closed':
            msg = "Treats are off in this time window."
        else:
            msg = f"Treat refused ({code})."
        self.last_refusal = {'code': code, 'used': used, 'cap': cap, 'resets_at': resets_at,
                             'reason': reason, 'message': msg, 'at': time.time(), **extra}
        return self.last_refusal

    @property
    def is_dispensing(self) -> bool:
        """True while a dispense (including its retry ladder) is running."""
        return self._dispense_active

    def cancel_dispense(self) -> bool:
        """Abort an in-flight dispense's retry ladder and anti-jam procedure.

        The current rotation is allowed to finish so the carousel stays on a
        slot boundary; only the remaining retries and the anti-jam sequence are
        skipped. No-op (returns False) if nothing is dispensing.
        """
        if not self._dispense_active:
            return False
        self._cancel_dispense = True
        self.logger.info("Dispense cancel requested — will stop after this rotation")
        return True

    @classmethod
    def _decode_drv_status(cls, drv_status: int) -> dict:
        """Decode DRV_STATUS into named flags."""
        return {name: bool(drv_status & (1 << bit))
                for name, bit in cls.DRV_STATUS_BITS.items()}

    def _check_tmc_diagnostics(self, context: str,
                               beam_confirmed: bool = False,
                               log_event: bool = True) -> list:
        """StallGuard/driver flags — DIAGNOSTIC ONLY, never gates success.

        StallGuard is proven unreliable at our ~1.9-3 RPM dispense speed
        (sgthrs=0 fleet-wide); the through-beam is the confirmation. Here we
        only read DRV_STATUS after a rotation: any stall/thermal/short flag
        becomes a spec `error` event and triggers the anti-jam wiggle —
        unless the beam already confirmed a treat (beam_confirmed): the flag
        raises spuriously on ordinary rotations, and wiggling a loaded
        carousel after a confirmed dispense shakes out extra treats.

        Returns the raised flag names ([] when none / unreadable) — the beam
        truth state machine reads a non-empty list as "motor stall flagged"
        (T-C -> jammed). log_event=False suppresses the error event (probe
        rotations while empty/jammed write none).
        """
        if not self.uart:
            return []
        try:
            drv_status = self._tmc_read(0x6F)
            if drv_status is None:
                return []
            flags = self._decode_drv_status(drv_status)
            raised = [k for k in self.DRV_STATUS_FAULTS if flags[k]]
            if not raised:
                return []
            self.logger.warning(f"TMC2209 driver fault after {context}: {raised}")
            if log_event:
                try:
                    wimz = get_wimz_store()
                    wimz.log_event(
                        None, 'error',
                        {'code': 'dispenser_stall',   # event code kept for downstream consumers
                         'detail': f"DRV_STATUS flags {raised} after {context}"},
                        label_source='auto_rule')
                except Exception:
                    pass
            # No anti-jam wiggle here. Shorts and overtemp are not jams, and
            # there is no stall signal to act on: StallGuard is disabled
            # fleet-wide (sgthrs=0). Real jams are caught by the beam-verified
            # retry ladder in dispense_treat().
            return raised
        except Exception as e:
            self.logger.debug(f"TMC diagnostic read failed: {e}")
            return []

    def _rotate_carousel(self) -> bool:
        """
        Dispense one treat with post-step preventive nudge.

        StallGuard cannot detect jams at our speed (~3 RPM).
        Instead, every dispense does a reverse-forward nudge AFTER stepping
        to clear any treat that got stuck mid-transition.

        Sequence:
        1. Forward 137 steps (advance one slot)
        2. Pause (let treat fall by gravity)
        3. Reverse 40 steps (loosen anything stuck)
        4. Forward 40 steps (re-seat to correct position)
        """
        try:
            self._abort = False
            self._refill_stop_requested = False
            self._enable_motor()
            time.sleep(0.05)

            # 1. Advance one slot
            self._step(self.steps_per_slot, self.CW, delay=self.step_delay)
            time.sleep(0.2)  # Let treat fall

            if self._abort:
                self._disable_motor()
                return False

            # 2. Post-dispense nudge — loosen any stuck treat
            self._step(self.reverse_steps, self.CCW, delay=0.004)
            time.sleep(0.1)
            self._step(self.reverse_steps, self.CW, delay=0.004)

            self._disable_motor()
            return True

        except Exception as e:
            self._disable_motor()
            self.logger.error(f"Carousel rotation error: {e}")
            return False

    # reason -> spec dispense_log.trigger vocabulary
    _TRIGGER_MAP = {
        'coaching_reward': 'attempt',
        'silent_guardian_reward': 'attempt',
        'mission_reward': 'attempt',
        'manual': 'manual_pilot',
        'schedule': 'schedule',
    }

    def dispense_treat(self, dog_id: Optional[str] = None, reason: str = "manual",
                       behavior: str = "", confidence: float = 0.0,
                       wimz_session_id: Optional[str] = None,
                       dog_name: Optional[str] = None,
                       command_id: Optional[str] = None):
        """
        Dispense a single treat.

        Args:
            wimz_session_id: spec session for the dispense_log row (modes pass
                theirs; falls back to the ambient session). The resulting
                dispense_id is exposed as self.last_wimz_dispense_id.
            dog_name: profile name for the reward event — dog_id is often a
                "dog_N" tracker slot id, so the name is what lets the relay
                boundary resolve the app's canonical dog_id for history.

        Returns:
            bool when dispenser_beam_truth_enabled is off (unchanged: True if
            treat was dispensed successfully). With beam truth on, a
            DispenseResult — truthy exactly when a treat came out — carrying
            confirmed / treats_counted / assumed / dispenser_state / attempts.
        """
        ctx = {'bt': self.beam_truth_active, 'counted': 0, 'attempts': 0,
               'assumed': False, 'confirmed': False}
        ok = self._dispense_treat_impl(dog_id, reason, behavior, confidence,
                                       wimz_session_id, dog_name, command_id, ctx)
        if not ctx['bt']:
            return ok
        res = DispenseResult(success=bool(ok), confirmed=ctx['confirmed'],
                             treats_counted=ctx['counted'], assumed=ctx['assumed'],
                             dispenser_state=self.dispenser_state,
                             attempts=ctx['attempts'])
        self.last_dispense_result = res
        return res

    def _dispense_treat_impl(self, dog_id, reason, behavior, confidence,
                             wimz_session_id, dog_name, command_id,
                             ctx: Dict[str, Any]) -> bool:
        """dispense_treat() body. Returns the legacy bool; fills ctx with the
        beam-truth details (ctx['bt'] says whether beam truth applies)."""
        acquired = self._dispense_lock.acquire(timeout=self.DISPENSE_TIMEOUT + 2)
        if not acquired:
            self.logger.error("Dispense lock timeout — previous operation stuck, forcing motor disable")
            self._disable_motor()
            return False
        self._dispense_active = True
        self._cancel_dispense = False
        try:
            # Auto-initialize if not already done
            if not self.initialized:
                self.logger.info("Auto-initializing dispenser on first use")
                if not self.initialize():
                    self.logger.error("Dispenser auto-initialization failed")
                    return False
            # Beam truth needs a beam (init can disable it)
            bt = ctx['bt'] = bool(ctx['bt'] and self.beam_enabled)
            start_state = self.dispenser_state if bt else 'ok'
            # empty/jammed: ONE probe rotation, no anti-jam, no re-dispense
            probe = start_state in ('empty', 'jammed')

            # Check daily limit (relay treat_schedule.daily_cap; 0 = block all)
            if self.treats_dispensed_today >= self.daily_limit:
                self.logger.warning(f"Daily treat limit reached ({self.daily_limit})")
                self._refuse('treat_cap_reached', reason)
                return False

            # Treat policy gate (protocol v2 settings: treat_schedule multiplier
            # + protocol cooldown; owner taps pass except at the daily cap).
            now = time.time()
            try:
                from services.reward.treat_policy import get_treat_policy
                decision = get_treat_policy().check(reason, now, self.treats_dispensed_today)
                if not decision.allowed:
                    self.logger.warning(
                        f"Dispense blocked by treat policy: {decision.code} "
                        f"(reason={reason} class={decision.reason_class} "
                        f"m={decision.multiplier} cooldown={decision.cooldown_s:.0f}s)")
                    from services.reward.treat_policy import wire_code
                    self._refuse(wire_code(decision.code), reason,
                                 policy_code=decision.code,
                                 cooldown_s=round(decision.cooldown_s, 1))
                    return False
            except Exception as e:
                self.logger.debug(f"treat policy check skipped: {e}")
            if now - self.last_dispense_time < self.min_dispense_interval:
                self.logger.warning("Dispense too soon after last dispense")
                self._refuse('treat_rate', reason, policy_code='min_interval')
                return False

            self.last_refusal = None
            try:
                self.last_wimz_dispense_id = None
                fire_mono = time.monotonic()
                counted = 0
                confirm_latency_ms = None
                overage = 0
                attempts = 0
                success = False

                self.dispense_started_mono = fire_mono

                # BEAM HEALTH gate. Blocked at rest or suspect -> the beam's
                # "no treat" answer is not trustworthy, so do NOT climb the
                # retry ladder (that is how one request became three treats).
                # One rotation, motor completion is the truth, confirmed=0.
                beam_trusted = self.beam_enabled
                if self.beam_enabled:
                    chk = self.check_beam(samples=3, interval_s=0.01)
                    if chk.get('blocked_at_rest'):
                        beam_trusted = False
                        self.logger.warning(
                            "Beam reads BROKEN at rest — treat lodged or sensor "
                            "misaligned; single rotation on motor truth (no retry ladder)")
                    elif self.beam_suspect and not bt:
                        # (Beam truth replaces the suspect gate: a carousel
                        # that keeps missing goes "empty" and gets 1-rotation
                        # probes instead.)
                        beam_trusted = False
                        self.logger.warning(
                            "Beam suspect (recent misses) — single rotation on motor "
                            "truth (no retry ladder); run /treat/beam/calibrate")
                # sensor_fault (start check) or a beam blocked right now: the
                # beam cannot answer, so motor truth with the treat "assumed".
                assume = bt and (start_state == 'sensor_fault' or not beam_trusted)
                if assume:
                    beam_trusted = False
                    probe = False
                max_attempts = 3 if (beam_trusted or assume) else 1
                if probe:
                    max_attempts = 1

                # DISPENSE-VERIFY ladder: rotate and count treats through the
                # beam (cap 2 — stacked pairs are real, more is a stale treat
                # counter). Zero treats -> re-dispense, up to 3 rotations.
                for attempt in range(1, max_attempts + 1):
                    attempts = attempt
                    attempt_mono = time.monotonic()
                    success = self._rotate_carousel()
                    if not success:
                        if assume and attempt < max_attempts:
                            continue  # sensor_fault: stop at the first motor OK
                        break  # motor-level failure — not a jam, stop the ladder
                    counted, latency, overage = self._count_beam_window(
                        attempt_mono, self.DISPENSE_CAP)
                    if latency is not None and confirm_latency_ms is None:
                        # latency from the ORIGINAL fire, for jam trending
                        confirm_latency_ms = latency + int((attempt_mono - fire_mono) * 1000)
                    if not beam_trusted or counted >= 1:
                        break
                    if self._cancel_dispense:
                        self.logger.info(
                            f"Dispense cancelled after attempt {attempt} — "
                            f"skipping remaining retries")
                        break
                    if attempt < max_attempts:
                        self.logger.warning(
                            f"Dispense attempt {attempt}: motor OK but no treat "
                            f"crossed beam — auto re-dispensing")

                cancelled = self._cancel_dispense
                if beam_trusted and success and not cancelled and not bt:
                    # Miss tracker: did the FIRST rotation confirm?
                    self._record_beam_outcome(attempts == 1 and counted >= 1)

                # Rung 4: three empty rotations -> full anti-jam, still counting
                # (never on a probe while empty/jammed)
                if (beam_trusted and success and counted == 0 and not cancelled
                        and not probe):
                    self.logger.warning(
                        "3 dispenses, zero treats counted — running anti-jam procedure")
                    attempts = 4
                    aj_mono = time.monotonic()
                    self._anti_jam_wiggle_inner()
                    counted, latency, overage = self._count_beam_window(
                        aj_mono, self.ANTIJAM_CAP)
                    if latency is not None and confirm_latency_ms is None:
                        confirm_latency_ms = latency + int((aj_mono - fire_mono) * 1000)

                # StallGuard/driver flags — diagnostic only, never gates success
                # (beam truth: a flag on a zero-treat call means "jammed")
                stall_flags = self._check_tmc_diagnostics(
                    'dispense rotation',
                    beam_confirmed=self.beam_enabled and counted >= 1,
                    log_event=not (bt and probe)) or []

                confirmed = 1 if counted >= 1 else 0
                # Without a (trusted) beam, motor completion is the only truth.
                # A degraded dispense that the beam happened to see still
                # credits what it counted.
                if beam_trusted:
                    credit = counted
                    self.last_dispense_confirmed = confirmed
                else:
                    credit = counted if counted >= 1 else (1 if success else 0)
                    self.last_dispense_confirmed = confirmed
                ctx['attempts'] = max(attempts, 1)
                if bt:
                    ctx['counted'] = credit if assume else counted
                    ctx['assumed'] = bool(assume and success)
                    ctx['confirmed'] = bool(credit >= 1 and success)

                # Spec dispense_log row (+ paired treat_dispensed event)
                try:
                    wimz = get_wimz_store()
                    wimz_dog = wimz.get_or_create_dog(legacy_id=dog_id) if dog_id else None
                    self.last_wimz_dispense_id = wimz.log_dispense(
                        wimz_session_id,
                        trigger=self._TRIGGER_MAP.get(reason, 'manual_pilot'),
                        dog_id=wimz_dog,
                        dispensed_confirmed=self.last_dispense_confirmed,
                        confirm_latency_ms=confirm_latency_ms,
                        dispensed_count=counted,
                        attempts=max(attempts, 1),
                        overage=overage)
                except Exception as e:
                    self.logger.warning(f"wimz dispense log failed: {e}")

                if beam_trusted and success and credit == 0 and cancelled:
                    # Operator aborted the ladder (double-tap / LB release)
                    # before it could prove anything — NOT evidence of an empty
                    # carousel. Previously this set empty_or_jammed sticky
                    # (2026-10-20 journal: every Xbox tap did it).
                    self.logger.info("Dispense cancelled with no treat counted — "
                                     "not flagging empty/jammed")
                    return False

                if bt and beam_trusted and success and credit == 0:
                    if probe:
                        # Already empty/jammed: stay there, quietly. The ERROR
                        # line and error event went out on the state change.
                        self.logger.info(
                            f"DISPENSER PROBE: no treat (state {start_state})")
                        return False
                    # T-C (stall flagged) / T-D (no stall), from "ok"
                    new_state = 'jammed' if stall_flags else 'empty'
                    if new_state == 'empty':
                        self._set_est_remaining(0)
                    self._set_dispenser_state(new_state)
                    self.logger.error(
                        "DISPENSER EMPTY/JAMMED: full retry ladder yielded no "
                        f"treats — carousel empty or needs repair (state {new_state}; "
                        "clears on the next treat the beam sees, or an owner treat count)")
                    if new_state == 'empty':
                        # (jammed: the dispenser_stall event was already
                        # written by _check_tmc_diagnostics above)
                        try:
                            get_wimz_store().log_event(
                                None, 'error',
                                {'code': 'dispenser_empty', 'attempts': attempts})
                        except Exception:
                            pass
                    publish_reward_event('dispenser_empty', {
                        'dog_id': dog_id,
                        'dog_name': dog_name,
                        'reason': reason,
                        'attempts': attempts,
                        'treats_loaded': self.treats_loaded,
                        'dispenser_state': new_state,
                        'timestamp': now
                    }, 'dispenser_service')
                    return False

                if beam_trusted and success and credit == 0:
                    # Full ladder exhausted, zero treats — out of treats or jam
                    # beyond anti-jam's reach. Sticky until refill/restart.
                    self.empty_or_jammed = True
                    self.logger.error(
                        "DISPENSER EMPTY/JAMMED: full retry ladder yielded no "
                        "treats — carousel empty or needs repair (sticky; "
                        "clears on treat-counter update or restart)")
                    try:
                        get_wimz_store().log_event(
                            None, 'error',
                            {'code': 'dispenser_empty', 'attempts': attempts})
                    except Exception:
                        pass
                    publish_reward_event('dispenser_empty', {
                        'dog_id': dog_id,
                        'dog_name': dog_name,
                        'reason': reason,
                        'attempts': attempts,
                        'treats_loaded': self.treats_loaded,
                        'timestamp': now
                    }, 'dispenser_service')
                    return False

                if success and credit > 0:
                    self.treats_dispensed_today += credit
                    self.last_dispense_time = now
                    self.last_dispense_mono = time.monotonic()
                    for _ in range(credit):
                        self._increment_treat_counter()
                    if bt and not assume:
                        # T-A / T-B on the beam count (state change pushes status)
                        self._apply_treats_seen(counted, start_state)
                    # A physically-confirmed dispense proves we're not empty
                    if confirmed:
                        self.empty_or_jammed = False

                    if dog_id:
                        self.dog_treat_counts[dog_id] = self.dog_treat_counts.get(dog_id, 0) + credit
                        self.dog_cooldowns[dog_id] = now

                    self.store.log_reward(
                        dog_id=dog_id,
                        behavior=behavior,
                        confidence=confidence,
                        success=True,
                        treats_dispensed=credit,
                        mission_name=self.state.mission.name
                    )

                    # ROBOT-STATE v2 A1: a dispense caused by a command that
                    # named a dog is "explicit". Engine rewards (coach / mission
                    # / SG) leave id_method None; the relay boundary then applies
                    # A2..A6 (marker, session dog, selected dog, sole dog, none).
                    # Nothing the robot infers by itself is ever "explicit":
                    # a Coach reward is attributed by marker (A2), else the
                    # session dog (A3).
                    id_method = 'explicit' if (dog_id and reason in COMMAND_REASONS) else None
                    try:
                        from services.reward.treat_policy import get_treat_policy
                        get_treat_policy().record_dispense(reason, now)
                    except Exception:
                        pass
                    evidence_id = None
                    if self._evidence_lookup is not None:
                        try:
                            evidence_id = self._evidence_lookup(fire_mono)
                        except Exception:
                            evidence_id = None
                    publish_reward_event('treat_dispensed', {
                        **({'evidence_id': evidence_id} if evidence_id else {}),
                        'dog_id': dog_id,
                        'dog_name': dog_name,
                        'id_method': id_method,
                        'reason': reason,
                        'command_id': command_id,
                        'behavior': behavior,
                        'confidence': confidence,
                        'treats_dispensed': credit,
                        'confirmed': self.last_dispense_confirmed,
                        'attempts': max(attempts, 1),
                        'total_today': self.treats_dispensed_today,
                        'remaining': self.treats_remaining,
                        'timestamp': now
                    }, 'dispenser_service')

                    # treats_remaining is derived from capacity - given, so it
                    # is already correct here — subtracting treats_dispensed_session
                    # again double-counted (log showed "19 remaining" then
                    # "Remaining: 18" for ONE treat).
                    remaining = self.treats_remaining
                    self.logger.info(
                        f"[TREAT] Dispensed {credit} treat(s) "
                        f"(confirmed={self.last_dispense_confirmed}, "
                        f"attempts={max(attempts, 1)}) #{self.treats_dispensed_today} today | "
                        f"Remaining: {remaining} | Dog: {dog_id or 'unknown'} | Reason: {reason}"
                    )
                    return True
                else:
                    self.logger.error("Carousel rotation failed")
                    return False

            except Exception as e:
                self.logger.error(f"Dispense error: {e}")
                return False
        finally:
            self._dispense_active = False
            self._cancel_dispense = False
            self._dispense_lock.release()

    def anti_jam_wiggle(self) -> bool:
        """Anti-jam sequence: reverse, pause, forward with extra steps to clear.

        DISPENSE-VERIFY: treats shaken loose are beam-counted (cap 6) into
        self.last_unjam_count, credited to the treat counters, and logged as
        a dispense_log row. Any treat out clears empty_or_jammed.
        """
        acquired = self._dispense_lock.acquire(timeout=self.DISPENSE_TIMEOUT + 2)
        if not acquired:
            self.logger.error("DISPENSER_UNJAM: Lock timeout")
            self._disable_motor()
            return False
        try:
            if not self.initialized:
                self.logger.error("DISPENSER_UNJAM: Not initialized")
                return False
            aj_mono = time.monotonic()
            result = self._anti_jam_wiggle_inner()
            counted, latency_ms, overage = self._count_beam_window(
                aj_mono, self.ANTIJAM_CAP)
            self.last_unjam_count = counted
            if self.beam_enabled:
                self.logger.info(f"DISPENSER_UNJAM: {counted} treat(s) crossed beam")
                try:
                    get_wimz_store().log_dispense(
                        None, trigger='manual_pilot',
                        dispensed_confirmed=1 if counted else 0,
                        confirm_latency_ms=latency_ms,
                        dispensed_count=counted, attempts=1, overage=overage)
                except Exception as e:
                    self.logger.warning(f"wimz unjam log failed: {e}")
                if counted > 0:
                    self.empty_or_jammed = False
                    self.treats_dispensed_today += counted
                    for _ in range(counted):
                        self._increment_treat_counter()
                    if self.beam_truth_active:
                        self._apply_treats_seen(counted, self.dispenser_state)
            return result
        finally:
            self._dispense_lock.release()

    def _anti_jam_wiggle_inner(self) -> bool:
        """Manual unjam: L1 gentle reverse-forward (5s) then L2 aggressive shake (3s)"""
        self.logger.info("DISPENSER_UNJAM: Starting — L1 (5s)")
        try:
            self._abort = False
            self._refill_stop_requested = False
            self._enable_motor()
            time.sleep(0.1)

            # L1: gentle reverse-forward for 5 seconds
            deadline = time.time() + 5.0
            cycle = 0
            while time.time() < deadline and not self._abort:
                cycle += 1
                self._step(self.reverse_steps, self.CCW, delay=0.006)
                time.sleep(0.15)
                if self._abort:
                    break
                self._step(self.steps_per_slot + self.reverse_steps, self.CW, delay=self.step_delay)
                time.sleep(0.15)
                self.logger.info(f"Unjam L1 cycle {cycle}")

            if self._abort:
                self._disable_motor()
                return False

            # L2: aggressive shaking for 3 seconds
            self.logger.info("DISPENSER_UNJAM: Escalating — L2 (3s)")
            deadline = time.time() + 3.0
            cycle = 0
            while time.time() < deadline and not self._abort:
                cycle += 1
                self._step(self.reverse_steps * 3, self.CCW, delay=0.003)
                time.sleep(0.08)
                if self._abort:
                    break
                self._step(self.reverse_steps * 3, self.CW, delay=0.003)
                time.sleep(0.08)
                self.logger.info(f"Unjam L2 shake {cycle}")

            if not self._abort:
                # Final forward to clear
                self._step(self.steps_per_slot + 20, self.CW, delay=0.006)
                time.sleep(0.15)

            self._disable_motor()
            self.logger.info("DISPENSER_UNJAM: Sequence complete")
            publish_reward_event('unjam_complete', {'timestamp': time.time()}, 'dispenser_service')
            return True

        except Exception as e:
            self._disable_motor()
            self.logger.error(f"Anti-jam error: {e}")
            return False

    def refill_step(self) -> bool:
        """
        Single refill step — keeps motor enabled between calls.
        Checks for stall and runs inline unjam if jammed.
        Checks _refill_stop_requested for instant stop.
        No treat counter decrement (refill, not dispensing).
        """
        # A stop *during* a refill must stay stopped — honour the flags only
        # while a session is still active.
        if self._refill_active and (self._abort or self._refill_stop_requested):
            self._disable_motor()
            self._refill_active = False
            return False

        if not self.initialized:
            if not self.initialize():
                return False

        if not self._refill_active:
            # New refill session: clear the latch left by the previous stop,
            # exactly as refill_continuous() does. Without this, refill_step()
            # returned False forever after any stop — the motor never moved and
            # the endpoint silently did nothing.
            self._abort = False
            self._refill_stop_requested = False
            self._enable_motor()
            time.sleep(0.05)
            self._refill_active = True

        self._refill_step_motor(self.steps_per_slot, self.CW, delay=0.004)

        if self._abort or self._refill_stop_requested:
            self._disable_motor()
            self._refill_active = False
            return False
        return True

    def _refill_step_motor(self, steps, direction, delay):
        """Step for refill — checks both _abort AND _refill_stop_requested every step."""
        lgpio.gpio_write(self.gpio_chip, self.dir_pin, direction)
        time.sleep(0.001)
        for i in range(steps):
            if self._abort or self._refill_stop_requested:
                return False
            lgpio.gpio_write(self.gpio_chip, self.step_pin, 1)
            time.sleep(delay)
            lgpio.gpio_write(self.gpio_chip, self.step_pin, 0)
            time.sleep(delay)
        return True

    def refill_continuous(self):
        """
        Continuous refill loop — runs until emergency_stop() is called.
        Runs server-side in a background thread. The Xbox controller just
        polls button state and calls /treat/stop when released.
        """
        if not self.initialized:
            if not self.initialize():
                return

        self._abort = False
        self._refill_stop_requested = False
        self._refill_active = True
        self._enable_motor()
        time.sleep(0.05)

        self.logger.info("Refill continuous: started")
        try:
            while not self._abort and not self._refill_stop_requested:
                self._refill_step_motor(self.steps_per_slot, self.CW, 0.004)
        except Exception as e:
            self.logger.error(f"Refill continuous error: {e}")
        finally:
            self._disable_motor()
            self._refill_active = False
            self.logger.info("Refill continuous: stopped")

    def refill_stop(self):
        """Stop refill mode — disable motor immediately."""
        self._refill_stop_requested = True
        self._disable_motor()
        self._refill_active = False
        self.logger.info("Refill stopped")

    def refill_mode(self, total_slots: int = 56) -> int:
        """
        Refill mode: step through slots slowly for loading treats.
        Returns number of slots advanced.

        total_slots is a fixed refill walk length, NOT the treat capacity.
        Deriving it from treat_capacity (2026-08-30) fed capacity back into
        the next refill: a short/stopped refill wrote a smaller capacity via
        set_treat_count(advanced), which shortened the following refill, and
        so on -- the carousel walk got progressively shorter each cycle.
        """
        with self._dispense_lock:
            if not self.initialized:
                if not self.initialize():
                    return 0

            self._enable_motor()
            time.sleep(0.1)
            advanced = 0

            try:
                for slot in range(total_slots):
                    self._step(self.steps_per_slot, self.CW)
                    advanced += 1
                    time.sleep(1.5)  # Pause for user to fill
            except Exception as e:
                self.logger.error(f"Refill mode error at slot {advanced}: {e}")
            finally:
                self._disable_motor()

            self.logger.info(f"Refill mode: advanced {advanced}/{total_slots} slots")
            return advanced

    def dispense_multiple(self, count: int, dog_id: Optional[str] = None,
                          reason: str = "manual") -> int:
        """Dispense multiple treats with pauses"""
        dispensed = 0
        for i in range(count):
            if self.dispense_treat(dog_id, reason, f"multi_{i+1}"):
                dispensed += 1
                if i < count - 1:
                    time.sleep(0.5)
            else:
                break
        self.logger.info(f"Dispensed {dispensed}/{count} treats")
        return dispensed

    def can_dispense_for_dog(self, dog_id: str) -> bool:
        """Check if we can dispense a treat for a specific dog"""
        if not self.initialized:
            return False
        if self.treats_dispensed_today >= self.daily_limit:
            return False
        return True

    # =========================================================================
    # TREAT COUNTER (unchanged from servo version)
    # =========================================================================

    def get_dog_treat_count(self, dog_id: str) -> int:
        return self.dog_treat_counts.get(dog_id, 0)

    def reset_daily_counters(self) -> None:
        self.treats_dispensed_today = 0
        self.dog_treat_counts.clear()
        self.logger.info("Daily treat counters reset")
        publish_reward_event('daily_reset', {'timestamp': time.time()}, 'dispenser_service')

    def set_daily_limit(self, limit: int) -> None:
        # 0 = block all treats today (relay allows a 0..100 cap)
        self.daily_limit = max(0, min(300, int(limit)))
        self.logger.info(f"Daily limit set to {self.daily_limit}")

    def _load_treat_counter(self):
        """Load treats_given + capacity, migrating the legacy 'remaining' key.

        Pre-2026-08-30 units stored 'treats_loaded' = treats REMAINING and
        decremented it, so the value could be (and on tb2 was) negative. There
        is no honest way to recover a real given-count from that, so a negative
        legacy value migrates to a clean zero; a sane one converts by
        difference.
        """
        cap = self.store.get_setting('treat_capacity')
        self.treat_capacity = (int(cap) if cap is not None
                               else self.DEFAULT_CAPACITY)

        stored = self.store.get_setting('treats_given')
        if stored is not None:
            self.treats_given = max(0, int(stored))
        else:
            legacy = self.store.get_setting('treats_loaded')
            if legacy is None:
                self.treats_given = 0
            else:
                legacy = int(legacy)
                if legacy < 0:
                    self.logger.warning(
                        f"Migrating corrupt legacy treat counter ({legacy} "
                        f"remaining) -> 0 given; re-set the count after refill")
                    self.treats_given = 0
                else:
                    self.treats_given = max(0, self.treat_capacity - legacy)
            self._save_treat_counter()

        self._empty_published = self.treats_remaining <= 0
        self.logger.info(
            f"Treat counter loaded: {self.treats_given} given "
            f"of {self.treat_capacity} capacity "
            f"({self.treats_remaining} remaining)")

    def _save_treat_counter(self):
        self.store.set_setting('treats_given', str(self.treats_given))
        self.store.set_setting('treat_capacity', str(self.treat_capacity))

    def _increment_treat_counter(self):
        """Count one beam-confirmed treat out of the carousel."""
        self.treats_given += 1
        self.treats_dispensed_session += 1
        self._save_treat_counter()

        remaining = self.treats_remaining
        self.logger.info(
            f"TREAT_COUNTER: {self.treats_given} given "
            f"of {self.treat_capacity} ({remaining} remaining)")

        # Fire on the TRANSITION to empty only. The old code republished this
        # on every dispense once the value went <= 0, spamming the app and
        # cloud history. Cleared by set_treat_count/reset (i.e. a refill).
        if remaining <= 0:
            if not self._empty_published:
                self._empty_published = True
                publish_reward_event('treats_empty', {
                    'treats_given': self.treats_given,
                    'treat_capacity': self.treat_capacity,
                    'treats_dispensed': self.treats_dispensed_session,
                    'treats_remaining': remaining,
                    'timestamp': time.time()
                }, 'dispenser_service')
        elif remaining < 5:
            publish_reward_event('treats_low', {
                'treats_given': self.treats_given,
                'treat_capacity': self.treat_capacity,
                'treats_remaining': remaining,
                'timestamp': time.time()
            }, 'dispenser_service')

    @property
    def treats_remaining(self) -> int:
        """Derived, never negative."""
        return max(0, self.treat_capacity - self.treats_given)

    @property
    def treats_loaded(self) -> int:
        """Back-compat alias for the pre-'given' field (= remaining).

        Kept so existing event payloads and the current app build keep working
        until they move to treats_given/treat_capacity. Read-only on purpose:
        the writable entry points are set_treat_count/reset_treat_counter.
        """
        return self.treats_remaining

    def set_treat_count(self, count: int, capacity: Optional[int] = None) -> None:
        """Declare a fresh load: `count` treats are now in the carousel.

        Zeroes treats_given (the count is "since last load") and takes `count`
        as the new capacity unless an explicit capacity is given — a refill of
        30 into a 44-slot carousel means 30 are available, not 44.
        """
        count = max(0, count)
        self.treat_capacity = max(0, capacity) if capacity is not None else count
        self.treats_given = 0
        self.treats_dispensed_session = 0
        self._empty_published = self.treats_remaining <= 0
        self._save_treat_counter()
        # Refill/counter update = human intervention — clear the sticky
        # empty-or-jammed state (DISPENSE-VERIFY reset rule)
        self.empty_or_jammed = False
        if self.beam_truth_active:
            # Owner says how many are in there: trust it until the beam disagrees
            self._set_est_remaining(count)
            if self.dispenser_state in ('empty', 'jammed'):
                self._set_dispenser_state('ok')
        self.logger.info(
            f"TREAT_COUNTER: loaded {self.treat_capacity}, given reset to 0")
        publish_reward_event('treats_loaded', {
            'treats_given': self.treats_given,
            'treat_capacity': self.treat_capacity,
            'treats_loaded': self.treats_loaded,
            'treats_dispensed': self.treats_dispensed_session,
            'treats_remaining': self.treats_remaining,
            'timestamp': time.time()
        }, 'dispenser_service')

    def reset_treat_counter(self) -> None:
        """Reset the given-count to zero, keeping the configured capacity."""
        self.treats_given = 0
        self.treats_dispensed_session = 0
        self._empty_published = self.treats_remaining <= 0
        self._save_treat_counter()
        self.empty_or_jammed = False  # DISPENSE-VERIFY reset rule
        self.logger.info(
            f"TREAT_COUNTER: given reset to 0 of {self.treat_capacity}")

    def test_dispense(self) -> bool:
        return self.dispense_treat(None, "test", "test")

    # =========================================================================
    # STATUS & CLEANUP
    # =========================================================================

    def get_status(self) -> Dict[str, Any]:
        status = {
            'initialized': self.initialized,
            'driver': 'stepper_tmc2209',
            'treats_dispensed_today': self.treats_dispensed_today,
            'daily_limit': self.daily_limit,
            'last_dispense_time': self.last_dispense_time,
            'time_since_last_dispense': time.time() - self.last_dispense_time if self.last_dispense_time > 0 else 999,
            'treats_given': self.treats_given,
            'treat_capacity': self.treat_capacity,
            'treats_loaded': self.treats_loaded,
            'treats_dispensed': self.treats_dispensed_session,
            'treats_remaining': self.treats_remaining,
            'treats_low': self.treats_remaining < 5,
            'beam_enabled': self.beam_enabled,
            'beam_suspect': self.beam_suspect,
            'beam_blocked_at_rest': self.beam_blocked_at_rest,
            'beam_recent_misses': self._beam_miss_count(),
            'dispensing': self._dispense_active,
            'empty_or_jammed': self.empty_or_jammed,
            'last_dispense_confirmed': self.last_dispense_confirmed,
            'dog_treat_counts': self.dog_treat_counts.copy(),
            'config': {
                'steps_per_slot': self.steps_per_slot,
                'step_delay': self.step_delay,
                'irun': self.irun,
                'microstepping': self.microstepping,
            },
            'active_cooldowns': {
                dog_id: max(0, 20.0 - (time.time() - last_time))
                for dog_id, last_time in self.dog_cooldowns.items()
                if time.time() - last_time < 20.0
            }
        }
        # Beam truth: dispenser_state / treats_level / dispenser_state_since
        status.update(self.dispenser_status_fields())

        # Read TMC2209 diagnostics if UART available
        if self.uart:
            try:
                drv_status = self._tmc_read(0x6F)  # DRV_STATUS register
                if drv_status is not None:
                    status['tmc2209'] = self._decode_drv_status(drv_status)
            except Exception:
                pass

        return status

    def cleanup(self) -> None:
        """Clean shutdown — disable motor, close GPIO and UART"""
        if self._beam_callback is not None:
            try:
                self._beam_callback.cancel()
            except Exception:
                pass
            self._beam_callback = None
        if self.gpio_chip is not None:
            try:
                lgpio.gpio_write(self.gpio_chip, self.en_pin, 1)  # Disable motor
                lgpio.gpio_write(self.gpio_chip, self.step_pin, 0)
                lgpio.gpiochip_close(self.gpio_chip)
            except Exception:
                pass
            self.gpio_chip = None

        if self.uart is not None:
            try:
                self.uart.close()
            except Exception:
                pass
            self.uart = None

        self.initialized = False
        self.logger.info("Dispenser service cleaned up")


# Global dispenser service instance
_dispenser_instance = None
_dispenser_lock = threading.Lock()


def get_dispenser_service() -> DispenserService:
    """Get the global dispenser service instance (singleton)"""
    global _dispenser_instance
    if _dispenser_instance is None:
        with _dispenser_lock:
            if _dispenser_instance is None:
                _dispenser_instance = DispenserService()
                if not _dispenser_instance.initialized:
                    _dispenser_instance.initialize()
    return _dispenser_instance
