#!/usr/bin/env python3
"""
Camera pan/tilt tracking service using servo_controller
Implements PID tracking of detected dogs
"""

import threading
import time
import logging
from typing import Dict, Any, Optional, Tuple

from core.bus import get_bus, publish_motion_event
from core.state import get_state, SystemMode
from core.hardware.servo_controller import get_servo_controller
from core.hardware.obsbot_gimbal import build_gimbal
from config.config_loader import get_config


class PanTiltService:
    """
    Camera tracking using servo controller
    PID tracking of detected dogs, scan patterns for vigilant mode
    """

    def __init__(self):
        self.bus = get_bus()
        self.state = get_state()
        self.logger = logging.getLogger('PanTiltService')

        # Servo controller
        self.servo = None
        self.servo_initialized = False

        # Tracking state
        self.tracking_enabled = False
        self.target_position = None  # (x, y) in frame coordinates
        self.target_bbox = None      # [x1, y1, x2, y2] in frame coordinates
        self.smoothed_target = None  # Smoothed target for less jitter
        self.last_detection_time = 0.0
        self.lost_target_time = 3.0  # seconds before starting scan
        self._edge_stable_since = None  # Track when dog first reached frame edge (for nudge tracking)
        self._active_reframe = None     # 'top' | 'bottom' | None — hysteresis state
        self._last_track_move_time = 0.0
        self._last_tilt_dir = 0.0       # +1 view down, -1 view up
        self._last_tilt_move_time = 0.0
        self.target_identified = False  # current target carries a dog identity

        # PID parameters
        self.pid_params = {
            'pan': {'kp': 0.08, 'ki': 0.002, 'kd': 0.04},   # Reduced 50% from previous
            'tilt': {'kp': 0.05, 'ki': 0.002, 'kd': 0.02}   # Reduced 50% from previous
        }

        # PID state
        self.pid_state = {
            'pan': {'error_sum': 0.0, 'last_error': 0.0},
            'tilt': {'error_sum': 0.0, 'last_error': 0.0}
        }

        # Smoothing factor for target position (0.0 = no smoothing, 0.95 = very smooth)
        self.target_smoothing = 0.92  # Increased from 0.85 for smoother motion

        # Camera parameters
        self.frame_width = 640
        self.frame_height = 640
        self.frame_center = (320, 320)
        self.deadzone = 60  # pixels - Increased from 50 for less jitter

        # Servo limits - defaults, overridden by robot config
        self.pan_limits = (10, 200)
        self.tilt_limits = (20, 160)
        self.center_pan = 110
        self.center_tilt = 90
        self.COACH_PAN_LIMITS = (55, 145)
        self.COACH_TILT_LIMITS = (25, 85)
        self._tilt_down_sign = 1.0  # +1: larger tilt = down (default); -1: larger tilt = up
        self.pan_units_per_degree = 1.0
        self.app_angle_scale = 1.0  # app D-pad offset multiplier (camera.app_angle_scale)

        # Load gimbal config from robot profile
        try:
            config = get_config()
            # Use raw dict — config.camera returns a CameraConfig object whose
            # __getattr__ catches .get() and returns None, breaking the read.
            cam = config.raw.get('camera', {})
            if cam:
                self.pan_limits = (cam.get('pan_min', 10), cam.get('pan_max', 200))
                self.tilt_limits = (cam.get('tilt_min', 20), cam.get('tilt_max', 160))
                self.center_pan = cam.get('pan_center', 110)
                self.center_tilt = cam.get('tilt_center', 90)
                self.COACH_PAN_LIMITS = (cam.get('coach_pan_min', 55), cam.get('coach_pan_max', 145))
                self.COACH_TILT_LIMITS = (cam.get('coach_tilt_min', 25), cam.get('coach_tilt_max', 85))
                # Per-unit servo direction: 'up' = larger tilt values point the
                # camera UP (tb5 convention), 'down' = larger values point DOWN.
                # The nudge/tracking math was written for 'down'; keep that as
                # default so unflagged units behave exactly as before.
                self._tilt_down_sign = -1.0 if cam.get('tilt_convention', 'down') == 'up' else 1.0
                # Pan servo units per real degree of turn (1.0 = units are degrees)
                self.pan_units_per_degree = float(cam.get('pan_units_per_degree', 1.0) or 1.0)
                self.app_angle_scale = float(cam.get('app_angle_scale', 1.0) or 1.0)
                self.logger.info(f"Gimbal limits from config: pan={self.pan_limits}, tilt={self.tilt_limits}")
        except Exception as e:
            self.logger.warning(f"Could not load gimbal config, using defaults: {e}")

        self.current_pan = self.center_pan
        self.current_tilt = self.center_tilt

        # Servo command rate limiting (debounce)
        self.last_servo_command_time = 0.0
        self.min_command_interval = 0.05  # 50ms minimum between servo commands

        # Movement smoothing for API commands
        self.smoothing_factor = 0.3  # 0.0 = no smoothing, 1.0 = maximum smoothing
        self.pending_pan = None  # Target pan from API (smoothed towards)
        self.pending_tilt = None  # Target tilt from API (smoothed towards)

        # Scan pattern (relative to calibrated center of 110)
        # (Named scan_pattern, not scan_positions: an attribute of that name
        # hid the scan_positions() method and broke every scan_for_dogs.)
        self.scan_pattern = [
            (70, 90),   # right (lower pan = right)
            (110, 90),  # center
            (150, 90),  # left (higher pan = left)
            (110, 60),  # up
            (110, 120)  # down
        ]
        self.scan_index = 0
        self.scan_delay = 2.0  # seconds per position

        # Manual camera control flag (app drive screen overrides auto-tracking)
        self._manual_camera_control = False
        # When the owner last steered the camera (joystick / servo commands);
        # look_step() refuses while that is recent.
        self._last_manual_move = 0.0
        self._look_lock = threading.Lock()

        # Subscribe to vision events
        self.bus.subscribe('vision', self._on_vision_event)

        # Control thread
        self.control_thread = None
        self.running = False
        self._stop_event = threading.Event()

    def initialize(self) -> bool:
        """Initialize servo controller"""
        try:
            # camera.gimbal: servo (PCA9685, default) | obsbot (UVC pan/tilt) | none
            gimbal = build_gimbal(get_config(), self.center_pan, self.center_tilt)
            if gimbal is not None:
                self._force_amp_channel_off()
            self.servo = gimbal if gimbal is not None else get_servo_controller()

            if self.servo.is_initialized():
                self.servo_initialized = True
                self.logger.info(f"Pan/tilt initialized ({getattr(self.servo, 'kind', 'servo')} gimbal)")

                # Center camera on startup
                self.center_camera(reason="startup")

                self.state.update_hardware(servos_initialized=True)
                return True
            else:
                self.logger.error("Servo controller initialization failed")
                return False

        except Exception as e:
            self.logger.error(f"Pan/tilt initialization error: {e}")
            return False

    def _force_amp_channel_off(self) -> None:
        """Without the ServoController (whose init forces every PCA9685 channel
        off) the ultrasonic amp relay on channel 2 must still start off. Only
        channel 2's registers are written; the gimbal channels are not touched."""
        try:
            import ultrasonic
            ultrasonic._set_amp_raw(False)
        except Exception as e:
            self.logger.warning(f"Could not force ultrasonic amp channel off: {e}")

    def _write_pan_tilt(self, pan: float, tilt: float, smooth: bool = False) -> Tuple[bool, bool]:
        """Lowest layer: one write for both axes where the gimbal supports it."""
        if hasattr(self.servo, 'set_pan_tilt'):
            ok = bool(self.servo.set_pan_tilt(pan, tilt))
            return ok, ok
        if smooth:      # servo path: exactly the calls made before this helper existed
            return (self.servo.set_camera_pan(pan, smooth=True),
                    self.servo.set_camera_pitch(tilt, smooth=True))
        return self.servo.set_camera_pan(pan), self.servo.set_camera_pitch(tilt)

    def _wait_settled(self) -> None:
        """Before a command reports done: wait for a self-aiming camera to arrive
        (servo gimbal: nothing to wait for)."""
        wait = getattr(self.servo, 'wait_settled', None)
        if wait is not None:
            wait()

    def start_tracking(self) -> bool:
        """Start tracking control loop"""
        if not self.servo_initialized:
            self.logger.error("Servos not initialized")
            return False

        if self.running:
            self.logger.warning("Tracking already running")
            return True

        self.running = True
        self._stop_event.clear()
        self.tracking_enabled = False  # Off by default — app enables explicitly

        self.control_thread = threading.Thread(
            target=self._control_loop,
            daemon=True,
            name="PanTiltControl"
        )
        self.control_thread.start()

        self.logger.info("Pan/tilt tracking started")
        publish_motion_event('tracking_started', {}, 'pan_tilt_service')
        return True

    def stop_tracking(self) -> None:
        """Stop tracking control loop"""
        if not self.running:
            return

        self.running = False
        self.tracking_enabled = False
        self._stop_event.set()

        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=2.0)

        self.logger.info("Pan/tilt tracking stopped")
        publish_motion_event('tracking_stopped', {}, 'pan_tilt_service')

    def _control_loop(self) -> None:
        """Main control loop"""
        last_update = time.time()
        previous_mode = None

        while not self._stop_event.wait(0.05):  # 20Hz control loop
            try:
                # Check if Xbox controller is running - if so, do NOTHING
                import subprocess
                try:
                    result = subprocess.run(['pgrep', '-f', 'xbox_hybrid_controller'],
                                          capture_output=True, timeout=0.1)
                    if result.returncode == 0:
                        # Xbox controller is active, skip ALL camera control
                        continue
                except:
                    pass

                current_mode = self.state.get_mode()

                # Recenter camera once on entering Coach/Mission mode
                if current_mode in (SystemMode.COACH, SystemMode.MISSION) and previous_mode != current_mode:
                    self.center_camera(reason=f"{current_mode.value}_mode_entry")
                    # Nudge/reframe tracking requires tracking_enabled, but the flag
                    # defaults to False and only the app toggle ever set it — so the
                    # coach handler exited at its first check and the clip-reframe
                    # never ran (diagnosed live 2026-07-25). Auto-enable on entry;
                    # the app toggle still works to turn it off afterward.
                    if not self.tracking_enabled:
                        self.tracking_enabled = True
                        self.logger.info(f"Entering {current_mode.value}: nudge tracking auto-enabled")
                    self.logger.info(f"Entering {current_mode.value}: camera centered")
                previous_mode = current_mode

                # Skip entire control loop in MANUAL mode to prevent conflicts
                if current_mode == SystemMode.MANUAL:
                    continue

                # Skip auto-tracking when app has manual camera control
                if self._manual_camera_control:
                    continue

                now = time.time()
                dt = now - last_update
                last_update = now

                if current_mode == SystemMode.COACH:
                    self._handle_coach_mode(dt)
                elif current_mode == SystemMode.MISSION:
                    # Mission mode also uses nudge tracking
                    self._handle_coach_mode(dt)
                elif current_mode == SystemMode.SILENT_GUARDIAN:
                    self._handle_silent_guardian_mode(dt)
                elif current_mode == SystemMode.IDLE:
                    self._handle_idle_mode()

            except Exception as e:
                self.logger.error(f"Control loop error: {e}")

    # --- Coach/Mission framing controller (rewritten 2026-10-03) -------------
    # The 2026-07-25 nudge loop tilted toward whichever frame edge the box
    # touched, at a fixed 6 deg/s, at 20 Hz, on a bbox that only updates at
    # <=5 Hz and was kept for 3 s. With no fit check, no hysteresis and no
    # stop condition, a dog taller than ~90% of the frame drove a limit cycle
    # (journal 2026-09-22 10:37: bottom-clipped -> tilt 90->59, top-clipped ->
    # 60->72, bottom -> 61->33 ...). Rules now:
    #   * one step per NEW bbox, never on a stale one;
    #   * a framing TARGET (bottom edge at 90% of the frame when the legs are
    #     cut off, box centre otherwise) with a proportional, rate-capped step;
    #   * hysteresis: a reframe starts at the 8 px margin and stops once the
    #     edge is >= 40 px clear; 1 s lockout after a direction reversal;
    #   * paws beat head: when the dog is too tall to fit, hold still rather
    #     than chase the head (stage 3 needs the legs for sit/down).
    CLIP_START_PX = 8          # edge margin that starts a reframe
    CLIP_CLEAR_PX = 40         # edge margin that ends it (hysteresis)
    FIT_FRACTION = 0.85        # box taller than this * frame -> can't be framed, hold
    BOTTOM_TARGET_FRACTION = 0.90   # where we want the bottom edge when legs were clipped
    REFRAME_STALE_S = 0.5      # don't act on a bbox older than this
    EDGE_DWELL_S = 0.5         # dog must be at the edge this long before we move
    REVERSAL_LOCKOUT_S = 1.0   # no move in the opposite tilt direction sooner than this
    MAX_REFRAME_DEG_S = 6.0    # rate cap while fixing a clipped edge
    MAX_NUDGE_DEG_S = 3.0      # rate cap for ordinary re-centring
    DEG_PER_PX = 0.08          # ~50 deg vertical FOV over the 640 px AI frame
    PROPORTIONAL_GAIN = 0.5    # fraction of the remaining error to take per step

    def _handle_coach_mode(self, dt: float) -> None:
        """Keep the whole dog in frame in COACH/MISSION (gentle, non-oscillating)."""
        if not self.tracking_enabled:
            return

        now = time.time()

        # No target, or target too old: hold position (never scan).
        if not self.target_position or (now - self.last_detection_time) > self.REFRAME_STALE_S:
            self._edge_stable_since = None
            self._active_reframe = None
            return

        # One step per new detection — the bbox the last move was based on is
        # already stale (the camera moved), acting on it again is overshoot.
        if self.last_detection_time <= self._last_track_move_time:
            return

        target_x, target_y = self.target_position
        center_x, center_y = self.frame_center
        H, W = self.frame_height, self.frame_width
        error_x = target_x - center_x
        error_y = target_y - center_y
        edge_threshold_x = W * 0.25
        edge_threshold_y = H * 0.25

        # --- vertical: decide how many pixels the VIEW should move down (+) ---
        tilt_px = 0.0
        reframing = False
        bbox = self.target_bbox
        if bbox:
            x1, y1, x2, y2 = bbox
            box_h = y2 - y1
            top_clear = y1
            bottom_clear = H - y2
            fits = box_h < self.FIT_FRACTION * H

            # Hysteresis: continue an active reframe until its edge is clear.
            active = self._active_reframe
            if active == 'bottom' and bottom_clear >= self.CLIP_CLEAR_PX:
                active = None
            elif active == 'top' and top_clear >= self.CLIP_CLEAR_PX:
                active = None

            if not fits:
                # Too tall to frame: hold. Chasing the head is what oscillated.
                active = None
            elif active is None:
                if bottom_clear <= self.CLIP_START_PX:
                    active = 'bottom'
                elif top_clear <= self.CLIP_START_PX and box_h < 0.7 * H:
                    # Only fix a clipped head when there is clear room to do
                    # so without pushing the paws out (paws have priority).
                    active = 'top'
            self._active_reframe = active

            if active == 'bottom':
                # Want the bottom edge at 90% of the frame: move view down.
                tilt_px = y2 - self.BOTTOM_TARGET_FRACTION * H
                reframing = True
            elif active == 'top':
                # Want the top edge at 10% of the frame: move view up.
                tilt_px = -(0.1 * H - y1)
                reframing = True
            elif fits and abs(error_y) > edge_threshold_y:
                tilt_px = error_y
        elif abs(error_y) > edge_threshold_y:
            tilt_px = error_y

        pan_needed = abs(error_x) > edge_threshold_x
        if not pan_needed and abs(tilt_px) < 1.0:
            self._edge_stable_since = None
            return

        # Dwell: the dog must sit at the edge for a moment, not just pass through.
        if self._edge_stable_since is None:
            self._edge_stable_since = now
            return
        if now - self._edge_stable_since < self.EDGE_DWELL_S:
            return

        elapsed = max(0.05, min(1.0, now - self._last_track_move_time))

        # --- pan: proportional toward the dog, rate-capped ---
        nudge_pan = 0.0
        if pan_needed:
            step = min(abs(error_x) * self.DEG_PER_PX * self.PROPORTIONAL_GAIN,
                       self.MAX_NUDGE_DEG_S * elapsed)
            # Dog right of centre -> pan right = decrease pan (existing convention)
            nudge_pan = -step if error_x > 0 else step

        # --- tilt: proportional toward the framing target, rate-capped ---
        nudge_tilt = 0.0
        if abs(tilt_px) >= 1.0:
            rate = self.MAX_REFRAME_DEG_S if reframing else self.MAX_NUDGE_DEG_S
            step = min(abs(tilt_px) * self.DEG_PER_PX * self.PROPORTIONAL_GAIN,
                       rate * elapsed)
            direction = 1.0 if tilt_px > 0 else -1.0   # +1 = view down
            # Reversal lockout: don't flip tilt direction within 1 s.
            if (self._last_tilt_dir and direction != self._last_tilt_dir
                    and now - self._last_tilt_move_time < self.REVERSAL_LOCKOUT_S):
                step = 0.0
            if step > 0:
                nudge_tilt = direction * self._tilt_down_sign * step
                self._last_tilt_dir = direction
                self._last_tilt_move_time = now

        if abs(nudge_pan) < 0.01 and abs(nudge_tilt) < 0.01:
            return

        new_pan = max(self.COACH_PAN_LIMITS[0],
                      min(self.COACH_PAN_LIMITS[1], self.current_pan + nudge_pan))
        new_tilt = max(self.COACH_TILT_LIMITS[0],
                       min(self.COACH_TILT_LIMITS[1], self.current_tilt + nudge_tilt))
        self._move_to_position(new_pan, new_tilt, force=True)
        self._last_track_move_time = now

        if reframing:
            if now - getattr(self, '_last_reframe_log', 0) >= 2.0:
                self._last_reframe_log = now
                self.logger.info(
                    f"Coach reframe: {self._active_reframe} edge clipped, tilting "
                    f"{'down' if tilt_px > 0 else 'up'} {abs(nudge_tilt):.2f} deg "
                    f"(tilt={self.current_tilt:.0f}, box_h={box_h:.0f}px)")
        else:
            self.logger.debug(f"Nudge: pan={nudge_pan:+.2f} tilt={nudge_tilt:+.2f}")

    def _handle_silent_guardian_mode(self, dt: float) -> None:
        """Handle camera in Silent Guardian mode - stationary wide shot, no scanning"""
        # Silent Guardian = fixed camera position for passive bark monitoring
        # Camera stays stationary - no scanning or tracking
        pass

    def _handle_idle_mode(self) -> None:
        """Handle idle mode - center camera"""
        # Check if we're in manual mode - if so, don't auto-center
        current_mode = self.state.get_mode()
        if current_mode == SystemMode.MANUAL:
            # Manual mode - don't interfere with Xbox controller
            return

        # Auto-center removed — only center on explicit user command or startup
        pass

    def _track_target(self, target: Tuple[float, float], dt: float) -> None:
        """Track target using PID control with smoothing"""
        target_x, target_y = target
        center_x, center_y = self.frame_center

        # Apply exponential smoothing to target position to reduce jitter
        if self.smoothed_target is None:
            self.smoothed_target = (target_x, target_y)
        else:
            smooth = self.target_smoothing
            self.smoothed_target = (
                smooth * self.smoothed_target[0] + (1 - smooth) * target_x,
                smooth * self.smoothed_target[1] + (1 - smooth) * target_y
            )

        # Use smoothed target for error calculation
        smooth_x, smooth_y = self.smoothed_target

        # Calculate errors from smoothed position
        error_x = smooth_x - center_x
        error_y = smooth_y - center_y

        # Check if target is in deadzone
        if abs(error_x) < self.deadzone and abs(error_y) < self.deadzone:
            return  # Target centered, no adjustment needed

        # PID control for pan (X axis)
        pan_adjustment = self._pid_control('pan', error_x, dt)
        new_pan = self.current_pan - pan_adjustment  # Invert for camera movement

        # PID control for tilt (Y axis)
        tilt_adjustment = self._pid_control('tilt', error_y, dt)
        new_tilt = self.current_tilt + tilt_adjustment

        # Apply limits and move servos
        self._move_to_position(new_pan, new_tilt)

    def _pid_control(self, axis: str, error: float, dt: float) -> float:
        """PID control calculation"""
        if dt <= 0:
            return 0.0

        params = self.pid_params[axis]
        state = self.pid_state[axis]

        # Proportional term
        p_term = params['kp'] * error

        # Integral term
        state['error_sum'] += error * dt
        i_term = params['ki'] * state['error_sum']

        # Derivative term
        error_rate = (error - state['last_error']) / dt
        d_term = params['kd'] * error_rate

        # Update state
        state['last_error'] = error

        # Combine terms
        output = p_term + i_term + d_term

        # Limit output
        max_output = 1.5  # degrees per iteration (was 3.0)
        return max(-max_output, min(max_output, output))

    def _scan_for_target(self) -> None:
        """Execute smooth sweep scan pattern with reduced range to prevent jerky movement."""
        # Smooth continuous scanning instead of jumping between positions
        current_time = time.time()

        # Create a smooth sweep pattern
        # Period increased from 10 to 20 seconds for slower sweep
        sweep_period = 20.0
        sweep_phase = (current_time % sweep_period) / sweep_period

        # Sweep back and forth
        if sweep_phase < 0.5:
            # Sweep left to right
            normalized_pos = sweep_phase * 2  # 0 to 1
        else:
            # Sweep right to left
            normalized_pos = 2 - (sweep_phase * 2)  # 1 to 0

        # Convert to pan angle - reduced range from 60-120 to 80-120 (40 degree sweep)
        target_pan = 80 + (normalized_pos * 40)

        # Keep tilt steady at center position for scanning
        target_tilt = self.center_tilt  # Use configured center

        # Smooth movement - only update if significant change
        pan_diff = abs(target_pan - self.current_pan)
        if pan_diff > 2:  # Only move if > 2 degrees difference
            # Limit speed for smooth motion - reduced from 3.0 to 1.5
            max_step = 1.5  # degrees per update
            if pan_diff > max_step:
                if target_pan > self.current_pan:
                    target_pan = self.current_pan + max_step
                else:
                    target_pan = self.current_pan - max_step

            self._move_to_position(target_pan, target_tilt)
            self.logger.debug(f"Smooth scan: pan={target_pan:.1f}°")

    def _move_to_position(self, pan: float, tilt: float, force: bool = False) -> None:
        """Move servos to specified position with limits, debounce, and smoothing

        Args:
            pan: Target pan angle
            tilt: Target tilt angle
            force: If True, bypass debounce (for internal tracking)
        """
        # Apply limits
        pan = max(self.pan_limits[0], min(self.pan_limits[1], pan))
        tilt = max(self.tilt_limits[0], min(self.tilt_limits[1], tilt))

        # Debounce: skip if too soon since last command (unless forced)
        now = time.time()
        if not force and (now - self.last_servo_command_time) < self.min_command_interval:
            return

        # Deadband: external callers need >1° change to avoid jitter chatter,
        # but forced internal tracking moves are intentionally sub-degree
        # (0.3°/call at 20Hz = the designed 2-6°/s nudge/reframe rates). The
        # old blanket 1° deadband silently swallowed every nudge, so the coach
        # nudge/reframe never physically moved the camera — found live
        # 2026-07-25: 35s of "tilting down" logs with tilt frozen at 90.
        min_delta = 0.2 if force else 1.0
        if abs(pan - self.current_pan) > min_delta or abs(tilt - self.current_tilt) > min_delta:
            try:
                self._write_pan_tilt(pan, tilt)

                self.current_pan = pan
                self.current_tilt = tilt
                self.last_servo_command_time = now

                # Update state
                self.state.update_hardware(
                    servo_positions={'pan': pan, 'tilt': tilt}
                )

                publish_motion_event('servo_moved', {
                    'pan': pan,
                    'tilt': tilt
                }, 'pan_tilt_service')

            except Exception as e:
                self.logger.error(f"Servo movement error: {e}")

    def center_camera(self, reason: str = "unknown") -> bool:
        """Center camera to calibrated default viewing position

        Uses self.center_pan and self.center_tilt which are the calibrated
        servo positions for the desired default viewing angle.
        """
        import traceback
        caller = traceback.extract_stack(limit=3)[0]
        self.logger.info(f"SERVO_CENTER: triggered by {reason} (from {caller.filename}:{caller.lineno})")
        # Check if Xbox controller is active - if so, don't center
        import subprocess
        try:
            result = subprocess.run(['pgrep', '-f', 'xbox_hybrid_controller'],
                                  capture_output=True, timeout=0.1)
            if result.returncode == 0:
                self.logger.debug("Xbox controller active, skipping camera center")
                return True  # Return success but don't actually center
        except:
            pass

        if not self.servo_initialized or not self.servo:
            self.logger.error("Servos not initialized")
            return False

        try:
            # Use configurable center positions instead of hardcoded values
            success_pan, success_tilt = self._write_pan_tilt(self.center_pan, self.center_tilt, smooth=True)
            self._wait_settled()

            if success_pan and success_tilt:
                self.current_pan = self.center_pan
                self.current_tilt = self.center_tilt
                self.logger.debug(f"Camera centered to pan={self.center_pan}, tilt={self.center_tilt}")
                publish_motion_event('camera_centered', {
                    'pan': self.center_pan,
                    'tilt': self.center_tilt
                }, 'pan_tilt_service')
                return True
            else:
                self.logger.warning(f"Center camera partial failure: pan={success_pan}, tilt={success_tilt}")
                return False
        except Exception as e:
            self.logger.error(f"Center camera error: {e}")
            return False

    def set_center_position(self, pan: int = None, tilt: int = None) -> None:
        """Configure the center position for the camera

        Args:
            pan: Pan center position in servo units (10-200), None to keep current
            tilt: Tilt center position in servo units (20-160), None to keep current
        """
        if pan is not None:
            self.center_pan = max(self.pan_limits[0], min(self.pan_limits[1], pan))
            self.logger.info(f"Center pan set to {self.center_pan}")
        if tilt is not None:
            self.center_tilt = max(self.tilt_limits[0], min(self.tilt_limits[1], tilt))
            self.logger.info(f"Center tilt set to {self.center_tilt}")

    def _on_vision_event(self, event) -> None:
        """Handle vision events"""
        if event.subtype == 'dog_detected':
            center = event.data.get('center', self.frame_center)
            identified = bool(event.data.get('dog_name'))
            now = time.time()
            # Target selection: one dog, not "whichever event came last". Two
            # boxes on the same animal (or a second dog) used to alternate the
            # target and drive the tilt back and forth (2026-10-03).
            if self.target_position and (now - self.last_detection_time) < 1.0:
                if self.target_identified and not identified:
                    return  # keep following the identified dog
                if not identified:
                    dx = center[0] - self.target_position[0]
                    dy = center[1] - self.target_position[1]
                    if (dx * dx + dy * dy) ** 0.5 > 200:
                        return  # a different, anonymous box — ignore
            self.target_position = (center[0], center[1])
            self.target_bbox = event.data.get('bbox')  # [x1, y1, x2, y2] or None
            self.target_identified = identified
            self.last_detection_time = now

            self.logger.debug(f"Target updated: {self.target_position}")

        elif event.subtype == 'detection_stopped':
            # Clear target
            self.target_position = None
            self.target_bbox = None
            self.target_identified = False

    def move_camera(self, pan: Optional[float] = None, tilt: Optional[float] = None,
                    smooth: bool = True) -> bool:
        """
        Move camera to specified position with optional smoothing

        Args:
            pan: Pan angle in degrees (10-200), None to keep current
            tilt: Tilt angle in degrees (20-160), None to keep current
            smooth: If True, apply smoothing to prevent jerky movements (default True)

        Returns:
            bool: True if movement was successful
        """
        if not self.servo_initialized:
            self.logger.error("Servos not initialized")
            return False
        self._last_manual_move = time.time()

        try:
            # Use current position if not specified
            target_pan = pan if pan is not None else self.current_pan
            target_tilt = tilt if tilt is not None else self.current_tilt

            # Apply smoothing for API commands to prevent jerkiness
            if smooth and self.smoothing_factor > 0:
                # Interpolate between current and target position
                smoothed_pan = self.current_pan + (target_pan - self.current_pan) * (1 - self.smoothing_factor)
                smoothed_tilt = self.current_tilt + (target_tilt - self.current_tilt) * (1 - self.smoothing_factor)

                # Store pending targets for gradual movement
                self.pending_pan = target_pan
                self.pending_tilt = target_tilt

                # Move to smoothed position
                self._move_to_position(smoothed_pan, smoothed_tilt)
                self.logger.debug(f"Camera smoothed to pan={smoothed_pan:.1f}° (target={target_pan:.1f}°)")
            else:
                # Direct movement
                self._move_to_position(target_pan, target_tilt)
                self.logger.info(f"Camera moved to pan={target_pan:.1f}°, tilt={target_tilt:.1f}°")

            return True

        except Exception as e:
            self.logger.error(f"Camera movement error: {e}")
            return False

    LOOK_SPEED_DPS = 30.0        # gentle: 45 degrees takes 1.5 s
    LOOK_JOYSTICK_HOLD_S = 3.0   # a joystick command this recent means "owner is steering"

    def offsets(self) -> Dict[str, float]:
        """Camera angle relative to the calibrated centre: pan + = right, tilt + = up."""
        return {'pan': round(self.center_pan - self.current_pan, 1) + 0.0,     # + 0.0: never "-0.0"
                'tilt': round((self.center_tilt - self.current_tilt) * self._tilt_down_sign, 1) + 0.0}

    def look_step(self, action: str, degrees: float = 15.0) -> Dict[str, Any]:
        """One bounded, gentle camera step for an assistant (relay `look`):
        pan_left | pan_right | tilt_up | tilt_down by `degrees`, or center.
        Clamped at the mechanical limits; the camera stays where it ends up.
        Returns {'ok': True, pan, tilt, limit_reached, moved_degrees} or
        {'ok': False, 'code': 'gimbal_busy' | 'invalid_action' | 'unavailable'}.
        """
        if action not in ('pan_left', 'pan_right', 'tilt_up', 'tilt_down', 'center'):
            return {'ok': False, 'code': 'invalid_action'}
        if not self.servo_initialized or not self.servo:
            return {'ok': False, 'code': 'unavailable'}
        if time.time() - self._last_manual_move < self.LOOK_JOYSTICK_HOLD_S:
            return {'ok': False, 'code': 'gimbal_busy'}
        if not self._look_lock.acquire(blocking=False):
            return {'ok': False, 'code': 'gimbal_busy'}
        was_manual = self._manual_camera_control
        try:
            self._manual_camera_control = True       # hold auto-tracking off during the step
            start_pan, start_tilt = self.current_pan, self.current_tilt
            want_pan, want_tilt = start_pan, start_tilt
            if action == 'center':
                want_pan, want_tilt = self.center_pan, self.center_tilt
            elif action == 'pan_left':
                want_pan = start_pan + degrees          # higher pan = left
            elif action == 'pan_right':
                want_pan = start_pan - degrees
            elif action == 'tilt_up':
                want_tilt = start_tilt - degrees * self._tilt_down_sign
            else:
                want_tilt = start_tilt + degrees * self._tilt_down_sign
            to_pan = max(self.pan_limits[0], min(self.pan_limits[1], want_pan))
            to_tilt = max(self.tilt_limits[0], min(self.tilt_limits[1], want_tilt))
            limit_reached = abs(to_pan - want_pan) > 0.01 or abs(to_tilt - want_tilt) > 0.01
            distance = max(abs(to_pan - start_pan), abs(to_tilt - start_tilt))
            dt = 0.05
            steps = max(1, int(distance / (self.LOOK_SPEED_DPS * dt) + 0.999))
            for i in range(1, steps + 1):
                if distance < 0.2:
                    break
                self._move_to_position(start_pan + (to_pan - start_pan) * i / steps,
                                       start_tilt + (to_tilt - start_tilt) * i / steps, force=True)
                if i < steps:
                    time.sleep(dt)
            self._wait_settled()
            moved = max(abs(self.current_pan - start_pan), abs(self.current_tilt - start_tilt))
            return {'ok': True, **self.offsets(), 'limit_reached': bool(limit_reached),
                    'moved_degrees': round(moved, 1)}
        finally:
            self._manual_camera_control = was_manual
            self._look_lock.release()

    def look_to(self, pan_deg: float, tilt_deg: float) -> Dict[str, Any]:
        """Absolute camera move for an assistant (relay `look_at`, Dog
        Identity v1 C8). Same convention as offsets(): pan + = right,
        tilt + = up, 0,0 = centre. Clamped at the limits look_step enforces,
        same speed, same gimbal_busy guards. Returns {'ok': True, pan, tilt,
        limit_reached} or {'ok': False, 'code': 'gimbal_busy' | 'unavailable'}.
        """
        if not self.servo_initialized or not self.servo:
            return {'ok': False, 'code': 'unavailable'}
        if time.time() - self._last_manual_move < self.LOOK_JOYSTICK_HOLD_S:
            return {'ok': False, 'code': 'gimbal_busy'}
        if not self._look_lock.acquire(blocking=False):
            return {'ok': False, 'code': 'gimbal_busy'}
        was_manual = self._manual_camera_control
        try:
            self._manual_camera_control = True       # hold auto-tracking off during the move
            start_pan, start_tilt = self.current_pan, self.current_tilt
            want_pan = self.center_pan - pan_deg                              # higher pan = left
            want_tilt = self.center_tilt - tilt_deg * self._tilt_down_sign
            to_pan = max(self.pan_limits[0], min(self.pan_limits[1], want_pan))
            to_tilt = max(self.tilt_limits[0], min(self.tilt_limits[1], want_tilt))
            limit_reached = abs(to_pan - want_pan) > 0.01 or abs(to_tilt - want_tilt) > 0.01
            # The relay waits 6 s for look_at; at look speed a stop-to-stop
            # move takes 12 s, so this uses the scan speed (about 4 s).
            self._glide(to_pan, to_tilt, self.LOOK_AT_SPEED_DPS)
            self._wait_settled()
            return {'ok': True, **self.offsets(), 'limit_reached': bool(limit_reached)}
        finally:
            self._manual_camera_control = was_manual
            self._look_lock.release()

    SCAN_SPEED_DPS = 90.0        # scan_for_dogs: brisk, so a full sweep fits its 15 s limit
    LOOK_AT_SPEED_DPS = 90.0     # look_at: any move done inside the relay's 6 s wait

    def _glide(self, to_pan: float, to_tilt: float, speed: float) -> None:
        start_pan, start_tilt = self.current_pan, self.current_tilt
        distance = max(abs(to_pan - start_pan), abs(to_tilt - start_tilt))
        if distance < 0.2:
            return
        dt = 0.05
        steps = max(1, int(distance / (speed * dt) + 0.999))
        for i in range(1, steps + 1):
            self._move_to_position(start_pan + (to_pan - start_pan) * i / steps,
                                   start_tilt + (to_tilt - start_tilt) * i / steps, force=True)
            if i < steps:
                time.sleep(dt)

    def scan_positions(self, step_degrees: float) -> list:
        """Servo pan values for a sweep: from the look-convention pan minimum
        (far left) every step_degrees of REAL turn, always ending on the pan
        maximum (far right)."""
        step = max(1.0, step_degrees * self.pan_units_per_degree)
        left, right = float(self.pan_limits[1]), float(self.pan_limits[0])   # higher servo value = left
        out, p = [], left
        while p > right + 0.5:
            out.append(p)
            p -= step
        out.append(right)
        return out

    def scan_sweep(self, step_degrees: float, settle_s: float, deadline_mono: float,
                   at_position) -> Dict[str, Any]:
        """Gimbal-only sweep for scan_for_dogs (Dog Identity v1 C7). Holds
        auto-tracking off, tilts to centre, visits scan_positions() calling
        at_position(index, offsets) after each settle, then ALWAYS returns to
        where it started and restores tracking. Stops early (partial) at
        deadline_mono. Returns {'ok': True, 'positions', 'partial'} or
        {'ok': False, 'code': 'gimbal_busy' | 'unavailable'}."""
        if not self.servo_initialized or not self.servo:
            return {'ok': False, 'code': 'unavailable'}
        if time.time() - self._last_manual_move < self.LOOK_JOYSTICK_HOLD_S:
            return {'ok': False, 'code': 'gimbal_busy'}
        if not self._look_lock.acquire(blocking=False):
            return {'ok': False, 'code': 'gimbal_busy'}
        was_manual = self._manual_camera_control
        p0, t0 = self.current_pan, self.current_tilt
        visited, partial = 0, False
        try:
            self._manual_camera_control = True
            for i, pan in enumerate(self.scan_positions(step_degrees)):
                if time.monotonic() >= deadline_mono:
                    partial = True
                    break
                self._glide(pan, self.center_tilt, self.SCAN_SPEED_DPS)
                self._wait_settled()
                time.sleep(settle_s)
                if time.monotonic() >= deadline_mono:
                    partial = True
                    break
                at_position(i, self.offsets())
                visited += 1
            return {'ok': True, 'positions': visited, 'partial': partial}
        finally:
            try:
                self._glide(p0, t0, self.SCAN_SPEED_DPS)
            finally:
                self._manual_camera_control = was_manual
                self._look_lock.release()

    def set_tracking_enabled(self, enabled: bool) -> None:
        """Enable/disable tracking"""
        self.tracking_enabled = enabled
        if enabled:
            self.logger.info("Tracking enabled")
        else:
            self.logger.info("Tracking disabled")

    def set_manual_camera(self, active: bool) -> None:
        """Enable/disable manual camera control from app drive screen.

        When active, auto-tracking and scanning are suppressed so the app
        can control the camera via move_camera() without interference.
        """
        self._manual_camera_control = active
        self.logger.info(f"Manual camera control {'enabled' if active else 'disabled'}")

    def get_status(self) -> Dict[str, Any]:
        """Get pan/tilt service status"""
        return {
            'initialized': self.servo_initialized,
            'running': self.running,
            'tracking_enabled': self.tracking_enabled,
            'manual_camera_control': self._manual_camera_control,
            'current_position': {'pan': self.current_pan, 'tilt': self.current_tilt},
            'target_position': self.target_position,
            'has_target': self.target_position is not None,
            'time_since_detection': time.time() - self.last_detection_time if self.last_detection_time > 0 else 999
        }

    def cleanup(self) -> None:
        """Clean shutdown"""
        self.stop_tracking()
        if self.servo:
            self.servo.cleanup()
        self.logger.info("Pan/tilt service cleaned up")


# Global pan/tilt service instance
_pantilt_instance = None
_pantilt_lock = threading.Lock()

def get_pantilt_service() -> PanTiltService:
    """Get the global pan/tilt service instance (singleton)"""
    global _pantilt_instance
    if _pantilt_instance is None:
        with _pantilt_lock:
            if _pantilt_instance is None:
                _pantilt_instance = PanTiltService()
    return _pantilt_instance