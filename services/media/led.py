#!/usr/bin/env python3
"""
LED service using led_controller
Creates patterns and visual feedback
"""

import threading
import time
import logging
from typing import Dict, Any, Optional, List, Tuple

from core.bus import get_bus, publish_system_event
from core.state import get_state, SystemMode
from core.hardware.led_controller import LEDController, LEDMode


class LedService:
    """
    LED service using LED controller
    Manages NeoPixel patterns and blue LED status
    """

    def __init__(self):
        self.bus = get_bus()
        self.state = get_state()
        self.logger = logging.getLogger('LedService')

        # LED controller
        self.led = None
        self.led_initialized = False

        # Blue LED command file monitoring for Xbox controller
        self.last_command_check = 0

        # Pattern definitions (from leds_v3.py)
        self.patterns = {
            'off': self._pattern_off,
            'idle': self._pattern_idle,
            'searching': self._pattern_searching,
            'dog_detected': self._pattern_dog_detected,
            'treat_launching': self._pattern_treat_launching,
            'error': self._pattern_error,
            'charging': self._pattern_charging,
            'rainbow': self._pattern_rainbow,
            'pulse_green': self._pattern_pulse_green,
            'pulse_blue': self._pattern_pulse_blue,
            'spinning_dot': self._pattern_spinning_dot,
            'celebration': self._pattern_celebration,
            'manual_rc': self._pattern_manual_rc,
            'blue_led_on': self._pattern_blue_led_on,
            'blue_led_off': self._pattern_blue_led_off,
            # New patterns for 165 LED strip
            'gradient_flow': self._pattern_gradient_flow,
            'chase': self._pattern_chase,
            'fire': self._pattern_fire,
            # Silent Guardian product patterns
            'attention': self._pattern_attention,
            'waiting_quiet': self._pattern_waiting_quiet,
            'dog_visible': self._pattern_dog_visible,
            # API convenience patterns (cloud commands)
            'pulse': self._pattern_pulse,       # Generic pulse (uses fire as fallback)
            'solid': self._pattern_solid,       # Solid blue
            'ambient': self._pattern_ambient,   # Gentle breathing effect
            'sleep': self._pattern_sleep,       # Sleep mode: slow dim pulse
            # Solid color patterns for app
            'solid_blue': self._pattern_solid_blue,
            'solid_red': self._pattern_solid_red,
            'solid_green': self._pattern_solid_green,
            'solid_white': self._pattern_solid_white,
            'solid_off': self._pattern_off,
            # Alert patterns
            'warning': self._pattern_warning,
            # Power-button long press accepted (network cancel -> AP mode)
            'network_cancel': self._pattern_network_cancel,
            'network_cancel_done': self._pattern_network_cancel_done,
        }

        # Pattern state
        self.current_pattern = 'off'
        self.current_color = None
        self._net_cancel_started = 0.0
        self.pattern_thread = None
        self.pattern_running = False
        self._stop_pattern = threading.Event()

        # Manual override state - when True, ignore automatic mode changes
        self.manual_override_active = False
        self.manual_override_timeout = 0.0

        # Subscribe to system mode changes
        self.bus.subscribe('system', self._on_system_event)

        # Colors (from existing LED controller)
        self.colors = {
            'off': (0, 0, 0),
            'red': (255, 0, 0),
            'green': (0, 255, 0),
            'blue': (0, 0, 255),
            'yellow': (255, 255, 0),
            'purple': (128, 0, 128),
            'cyan': (0, 255, 255),
            'white': (255, 255, 255),
            'orange': (255, 165, 0),
            'pink': (255, 192, 203),
            'dim_white': (30, 30, 30),
            'warm_white': (255, 180, 120)
        }

    def initialize(self, start_idle: bool = True) -> bool:
        """Initialize LED controller.

        start_idle=False is used by set_pattern's lazy-init retry: without it,
        initialize() re-entrantly spawned an idle thread in the middle of the
        outer set_pattern call, which then leaked past the stop logic.
        """
        try:
            self.led = LEDController()

            if self.led.is_initialized():
                self.led_initialized = True
                self.logger.info("LED system initialized")
                if start_idle:
                    self.set_pattern('idle')
                self.state.update_hardware(leds_initialized=True)
                return True
            else:
                self.logger.error("LED controller initialization failed")
                return False

        except Exception as e:
            self.logger.error(f"LED initialization error: {e}")
            return False

    def set_pattern(self, pattern_name: str, duration: Optional[float] = None,
                   color: Optional[str] = None, manual_override: bool = False, **kwargs) -> bool:
        """
        Set LED pattern

        Args:
            pattern_name: Name of pattern to run
            duration: Duration to run pattern (None = indefinite)
            color: Color override for pattern
            manual_override: If True, prevents automatic overrides for 30 seconds
            **kwargs: Additional pattern parameters

        Returns:
            bool: True if pattern started successfully
        """
        if not self.led_initialized:
            # Retry init (start_idle=False: we're about to start a pattern —
            # a nested set_pattern('idle') here would leak an idle thread)
            self.initialize(start_idle=False)
            if not self.led_initialized:
                return False

        if pattern_name not in self.patterns:
            self.logger.warning(f"Unknown pattern: {pattern_name}")
            return False

        # Set manual override if requested
        if manual_override:
            self.manual_override_active = True
            self.manual_override_timeout = time.time() + 30.0  # 30 seconds
            self.logger.info("LED manual override activated for 30 seconds")

        # Stop current pattern
        self._stop_current_pattern()

        try:
            self.current_pattern = pattern_name
            self.current_color = color

            # Update state
            self.state.update_hardware(led_pattern=pattern_name)

            # Publish event
            publish_system_event('led_pattern_changed', {
                'pattern': pattern_name,
                'duration': duration,
                'color': color,
                'manual_override': manual_override,
                'kwargs': kwargs
            }, 'led_service')

            # Supersede any old thread BEFORE clearing the stop event: a
            # leaked thread that outlived the join must see itself replaced
            # (via _should_stop) the moment the event is no longer set.
            self.pattern_thread = threading.Thread(
                target=self._run_pattern,
                args=(pattern_name, duration, color, kwargs),
                daemon=True,
                name=f"LEDPattern_{pattern_name}"
            )
            self._stop_pattern.clear()
            self.pattern_thread.start()

            self.logger.info(f"LED pattern started: {pattern_name} (manual: {manual_override})")
            return True

        except Exception as e:
            self.logger.error(f"Pattern start error: {e}")
            return False

    def _should_stop(self) -> bool:
        """Pattern threads poll this each frame.

        True when the shared stop event is set OR the calling thread has been
        superseded (self.pattern_thread now points at a newer thread). The
        supersession check is what kills leaked threads: the old shared-bool
        guard let a finished thread clear pattern_running for ALL threads, so
        _stop_current_pattern no-opped and a stale idle loop kept repainting
        (dim-)white at ~2.5Hz underneath every later pattern.
        """
        if self._stop_pattern.is_set():
            return True
        return threading.current_thread() is not self.pattern_thread

    def _stop_current_pattern(self) -> None:
        """Stop current pattern (unconditionally — see _should_stop)."""
        self._stop_pattern.set()
        if self.pattern_thread and self.pattern_thread.is_alive():
            self.pattern_thread.join(timeout=2.0)
            # If thread is still alive after join, warn and wait more
            if self.pattern_thread.is_alive():
                self.logger.warning("LED pattern thread slow to stop, waiting...")
                self.pattern_thread.join(timeout=2.0)

    def _run_pattern(self, pattern_name: str, duration: Optional[float],
                    color: Optional[str], kwargs: Dict[str, Any]) -> None:
        """Run pattern in thread"""
        self.pattern_running = True
        start_time = time.time()

        try:
            pattern_func = self.patterns[pattern_name]
            pattern_func(duration, color, **kwargs)

        except Exception as e:
            self.logger.error(f"Pattern execution error: {e}")

        finally:
            self.pattern_running = False
            self.logger.debug(f"Pattern finished: {pattern_name}")

    # Pattern implementations
    def _hold_solid(self, color_name: str, duration: Optional[float],
                    resend_interval: float = 0.3) -> None:
        """Hold a solid color, re-sending the frame every resend_interval.

        Motor PWM noise can glitch the first pixels of the strip (they latch a
        corrupted frame — typically green, since WS2812 byte order is GRB).
        A write-once pattern leaves that glitch lit indefinitely; periodic
        re-sends erase it within one interval. Hardware root cause is the
        3.3V data line (see hardware_specs.md) — this is the software backstop.
        """
        if self.led.pixels:
            self.led.set_solid_color(color_name)

        start_time = time.time()
        last_send = start_time
        while not self._should_stop():
            # Check for blue LED commands from Xbox controller
            self.check_blue_led_commands()

            if duration and (time.time() - start_time) >= duration:
                break

            if self.led.pixels and (time.time() - last_send) >= resend_interval:
                self.led.set_solid_color(color_name)
                last_send = time.time()

            time.sleep(0.1)  # Check every 100ms

    def _pattern_off(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Turn off all LEDs (NeoPixels only - blue LED controlled by Xbox X button)"""
        self._hold_solid('off', duration)

    def _pattern_idle(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Idle pattern - dim white (NeoPixels only)"""
        self._hold_solid('dim_white', duration)

    def _pattern_searching(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Searching pattern - spinning cyan dot"""
        if not self.led.pixels:
            return

        search_color = color or 'cyan'
        while not self._should_stop():
            for i in range(self.led.neopixel_count):
                if self._should_stop():
                    break

                # Check for blue LED commands from Xbox controller
                self.check_blue_led_commands()

                self.led.pixels.fill(self.colors['off'])
                self.led.pixels[i] = self.colors[search_color]
                self.led.pixels.show()
                time.sleep(0.08)

    def _pattern_dog_detected(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Dog detected - solid green (NeoPixels only)"""
        if duration:
            self._hold_solid('green', duration)
        elif self.led.pixels:
            self.led.set_solid_color('green')

    def _pattern_treat_launching(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Treat launching - bright white flash (NeoPixels only)"""
        if self.led.pixels:
            self.led.set_solid_color('white')
        # Blue LED controlled separately by Xbox controller X button

        time.sleep(0.5)

        if self.led.pixels:
            self.led.set_solid_color('off')
        # Blue LED controlled separately by Xbox controller X button

    def _pattern_error(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Error pattern - flashing red"""
        flash_count = 0
        max_flashes = 10 if duration else 999

        while not self._should_stop() and flash_count < max_flashes:
            if self.led.pixels:
                self.led.set_solid_color('red')
            # Blue LED controlled separately by Xbox controller X button
            time.sleep(0.3)

            if self.led.pixels:
                self.led.set_solid_color('off')
            # Blue LED controlled separately by Xbox controller X button
            time.sleep(0.3)

            flash_count += 1

    def _pattern_charging(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Charging pattern - pulsing yellow"""
        while not self._should_stop():
            self._pulse_effect('yellow', 2.0)

    def _pattern_rainbow(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Rainbow pattern - cycling rainbow"""
        if not self.led.pixels:
            return

        start_time = time.time()
        while not self._should_stop():
            if duration and time.time() - start_time > duration:
                break

            for j in range(255):
                if self._should_stop():
                    break

                for i in range(self.led.neopixel_count):
                    pixel_index = (i * 256 // self.led.neopixel_count) + j
                    self.led.pixels[i] = self._wheel(pixel_index & 255)

                self.led.pixels.show()
                time.sleep(0.05)

    def _pattern_pulse_green(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Pulsing green pattern"""
        self._pulse_effect('green', duration or 5.0)

    def _pattern_pulse_blue(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Pulsing blue pattern"""
        self._pulse_effect('blue', duration or 5.0)

    def _pattern_spinning_dot(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Spinning dot pattern"""
        if not self.led.pixels:
            return

        dot_color = color or 'cyan'
        start_time = time.time()

        while not self._should_stop():
            if duration and time.time() - start_time > duration:
                break

            for i in range(self.led.neopixel_count):
                if self._should_stop():
                    break

                self.led.pixels.fill(self.colors['off'])
                self.led.pixels[i] = self.colors[dot_color]
                self.led.pixels.show()
                time.sleep(0.08)

    def _pattern_celebration(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Celebration pattern - rainbow then pulse"""
        # Rainbow for 2 seconds
        self._pattern_rainbow(2.0, None)

        if not self._should_stop():
            # Pulse green for 1 second
            self._pulse_effect('green', 1.0)

        if not self._should_stop():
            # Final bright flash
            if self.led.pixels:
                self.led.set_solid_color('white')
            time.sleep(0.2)
            if self.led.pixels:
                self.led.set_solid_color('off')

    def _pattern_manual_rc(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Manual RC mode - purple base with flashing green (NeoPixels only)"""
        if not self.led.pixels:
            return

        # Blue LED controlled separately by Xbox controller X button

        start_time = time.time()
        while not self._should_stop():
            if duration and time.time() - start_time > duration:
                break

            # Purple base for 1 second
            self.led.pixels.fill(self.colors['purple'])
            self.led.pixels.show()
            time.sleep(0.5)

            if self._should_stop():
                break

            # Flash green briefly
            self.led.pixels.fill(self.colors['green'])
            self.led.pixels.show()
            time.sleep(0.1)

            if self._should_stop():
                break

            # Back to purple
            self.led.pixels.fill(self.colors['purple'])
            self.led.pixels.show()
            time.sleep(0.5)

    def _pulse_effect(self, color_name: str, duration: float) -> None:
        """Pulsing effect for specified duration"""
        if not self.led.pixels:
            return

        base_color = self.colors[color_name]
        steps = 20
        start_time = time.time()

        while not self._should_stop() and time.time() - start_time < duration:
            # Fade in
            for step in range(steps):
                if self._should_stop():
                    return

                brightness = step / steps
                color = tuple(int(c * brightness) for c in base_color)
                self.led.pixels.fill(color)
                self.led.pixels.show()
                time.sleep(0.05)

            # Fade out
            for step in range(steps, 0, -1):
                if self._should_stop():
                    return

                brightness = step / steps
                color = tuple(int(c * brightness) for c in base_color)
                self.led.pixels.fill(color)
                self.led.pixels.show()
                time.sleep(0.05)

    def _wheel(self, pos: int) -> Tuple[int, int, int]:
        """Color wheel function for rainbow effect"""
        if pos < 85:
            return (pos * 3, 255 - pos * 3, 0)
        elif pos < 170:
            pos -= 85
            return (255 - pos * 3, 0, pos * 3)
        else:
            pos -= 170
            return (0, pos * 3, 255 - pos * 3)

    def set_mode(self, mode: LEDMode, manual_override: bool = False) -> bool:
        """Set LED mode (compatibility with existing code).

        manual_override=True holds the pattern against automatic mode changes
        for 30s — use it for operator-driven changes (Xbox, app).
        """
        mode_patterns = {
            LEDMode.OFF: 'off',
            LEDMode.IDLE: 'idle',
            LEDMode.SEARCHING: 'searching',
            LEDMode.DOG_DETECTED: 'dog_detected',
            LEDMode.TREAT_LAUNCHING: 'treat_launching',
            LEDMode.ERROR: 'error',
            LEDMode.CHARGING: 'charging',
            LEDMode.MANUAL_RC: 'manual_rc'
        }

        pattern = mode_patterns.get(mode)
        if pattern is None:
            # Modes added after this map was written (gradient_flow, chase,
            # fire, ...) carry their pattern name directly. Falling straight
            # through to 'idle' silently swallowed them.
            candidate = getattr(mode, 'value', str(mode))
            if candidate in self.patterns:
                pattern = candidate
            else:
                self.logger.warning(
                    f"LED mode {candidate!r} has no matching pattern — using idle")
                pattern = 'idle'
        return self.set_pattern(pattern, manual_override=manual_override)

    def celebration_sequence(self, duration: float = 5.0) -> bool:
        """Run celebration sequence"""
        return self.set_pattern('celebration', duration)

    def get_available_patterns(self) -> List[str]:
        """Get list of available patterns"""
        return list(self.patterns.keys())

    def get_status(self) -> Dict[str, Any]:
        """Get LED service status"""
        return {
            'initialized': self.led_initialized,
            'current_pattern': self.current_pattern,
            'pattern_running': self.pattern_running,
            'available_patterns': len(self.patterns),
            'neopixel_count': self.led.neopixel_count if self.led else 0,
            'blue_led_on': self.led.blue_is_on if self.led else False
        }

    def _pattern_blue_led_on(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Turn blue LED on (Xbox X button)"""
        if self.led:
            success = self.led.blue_on()
            self.logger.info(f"Blue LED turned ON: {success}")

    def _pattern_blue_led_off(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Turn blue LED off (Xbox X button)"""
        if self.led:
            success = self.led.blue_off()
            self.logger.info(f"Blue LED turned OFF: {success}")

    # ========== NEW PATTERNS FOR 165 LED STRIP ==========

    def _pattern_gradient_flow(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Smooth flowing gradient - perfect for silicone bead diffusion"""
        if not self.led.pixels:
            return

        hue_offset = 0
        speed = kwargs.get('speed', 0.5)  # Hue change per frame
        start_time = time.time()

        while not self._should_stop():
            if duration and time.time() - start_time > duration:
                break

            for i in range(self.led.neopixel_count):
                if self._should_stop():
                    break
                # Calculate hue based on position and time offset
                hue = (hue_offset + (i * 360 / self.led.neopixel_count)) % 360
                rgb = self._hsv_to_rgb(hue, 1.0, 0.8)
                self.led.pixels[i] = rgb

            self.led.pixels.show()
            hue_offset = (hue_offset + speed) % 360
            time.sleep(0.03)

    def _pattern_chase(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Comet with trailing fade - optimized for 165 LEDs"""
        if not self.led.pixels:
            return

        base_color = self.colors.get(color, self.colors['cyan'])
        tail_length = kwargs.get('tail_length', 25)  # Longer tail for 165 LEDs
        start_time = time.time()

        position = 0
        while not self._should_stop():
            if duration and time.time() - start_time > duration:
                break

            self.led.pixels.fill(self.colors['off'])

            for i in range(tail_length):
                pixel_pos = (position - i) % self.led.neopixel_count
                brightness = 1.0 - (i / tail_length)
                dimmed = tuple(int(c * brightness) for c in base_color)
                self.led.pixels[pixel_pos] = dimmed

            self.led.pixels.show()
            position = (position + 1) % self.led.neopixel_count
            time.sleep(0.015)  # Fast for smooth chase effect

    def _pattern_fire(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Flickering fire effect with orange/red/yellow"""
        if not self.led.pixels:
            return

        import random

        # Fire color palette
        fire_colors = [
            (255, 0, 0),      # Red
            (255, 50, 0),     # Orange-red
            (255, 100, 0),    # Orange
            (255, 150, 0),    # Yellow-orange
            (255, 200, 50),   # Yellow
        ]

        # Heat array for each pixel
        heat = [0] * self.led.neopixel_count
        start_time = time.time()

        while not self._should_stop():
            if duration and time.time() - start_time > duration:
                break

            # Cool down every cell a little
            for i in range(self.led.neopixel_count):
                heat[i] = max(0, heat[i] - random.randint(0, 5))

            # Heat rises - spread heat upward
            for i in range(self.led.neopixel_count - 1, 2, -1):
                heat[i] = (heat[i - 1] + heat[i - 2] + heat[i - 2]) // 3

            # Random sparks near bottom
            if random.randint(0, 100) < 60:  # 60% chance of spark
                spark_pos = random.randint(0, min(15, self.led.neopixel_count - 1))
                heat[spark_pos] = min(255, heat[spark_pos] + random.randint(100, 200))

            # Convert heat to LED colors
            for i in range(self.led.neopixel_count):
                color_index = min(len(fire_colors) - 1, heat[i] // 52)
                brightness = min(1.0, heat[i] / 255.0)
                base = fire_colors[color_index]
                dimmed = tuple(int(c * brightness) for c in base)
                self.led.pixels[i] = dimmed

            self.led.pixels.show()
            time.sleep(0.04)

    def _hsv_to_rgb(self, h: float, s: float, v: float) -> Tuple[int, int, int]:
        """Convert HSV to RGB for gradient patterns"""
        h = h / 60.0
        i = int(h) % 6
        f = h - int(h)
        p = v * (1 - s)
        q = v * (1 - s * f)
        t = v * (1 - s * (1 - f))

        if i == 0: r, g, b = v, t, p
        elif i == 1: r, g, b = q, v, p
        elif i == 2: r, g, b = p, v, t
        elif i == 3: r, g, b = p, q, v
        elif i == 4: r, g, b = t, p, v
        else: r, g, b = v, p, q

        return (int(r * 255), int(g * 255), int(b * 255))

    # ========== SILENT GUARDIAN PRODUCT PATTERNS ==========

    def _pattern_attention(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """
        Attention pattern for bark intervention - RED pulse flashes
        Used when Silent Guardian starts an intervention
        """
        if not self.led.pixels:
            return

        duration = duration or 3.0
        start_time = time.time()
        flash_count = 0

        while not self._should_stop() and (time.time() - start_time) < duration:
            # Quick red flash
            self.led.set_solid_color('red')
            time.sleep(0.15)
            self.led.set_solid_color('off')
            time.sleep(0.15)
            flash_count += 1

            # Brief pause every 3 flashes
            if flash_count % 3 == 0:
                time.sleep(0.2)

        # End with LEDs off
        self.led.set_solid_color('off')

    def _pattern_waiting_quiet(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """
        Waiting for quiet pattern - slow AMBER breathing pulse
        Used while waiting for dog to calm down after intervention
        """
        if not self.led.pixels:
            return

        duration = duration or 60.0  # Can run for up to 90 seconds
        start_time = time.time()
        # Amber color (orange-ish)
        amber = (255, 140, 0)

        while not self._should_stop() and (time.time() - start_time) < duration:
            # Breathe in (fade up) - 1.5 seconds
            for brightness in range(0, 100, 5):
                if self._should_stop():
                    break
                factor = brightness / 100.0
                r = int(amber[0] * factor)
                g = int(amber[1] * factor)
                b = int(amber[2] * factor)
                self.led.pixels.fill((r, g, b))
                self.led.pixels.show()
                time.sleep(0.075)

            # Breathe out (fade down) - 1.5 seconds
            for brightness in range(100, 0, -5):
                if self._should_stop():
                    break
                factor = brightness / 100.0
                r = int(amber[0] * factor)
                g = int(amber[1] * factor)
                b = int(amber[2] * factor)
                self.led.pixels.fill((r, g, b))
                self.led.pixels.show()
                time.sleep(0.075)

        # End with LEDs off
        self.led.set_solid_color('off')

    def _pattern_dog_visible(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """
        Dog visible and came when called - solid GREEN
        Used when dog responds to calling sequence
        """
        if not self.led.pixels:
            return

        duration = duration or 5.0
        self.led.set_solid_color('green')

        start_time = time.time()
        while not self._should_stop() and (time.time() - start_time) < duration:
            time.sleep(0.1)

        # Don't turn off - let celebration pattern take over

    # ========== END NEW PATTERNS ==========

    # ========== API CONVENIENCE PATTERNS ==========

    def _pattern_pulse(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """
        Generic pulse pattern - uses fire effect as it's visually appealing
        Called via API command: led pattern=pulse
        """
        # Fire pattern provides a nice pulsing/flickering effect
        self._pattern_fire(duration, color, **kwargs)

    def _pattern_solid(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """
        Solid color pattern - defaults to blue
        Called via API command: led pattern=solid
        """
        if not self.led.pixels:
            return

        # Use provided color or default to blue
        solid_color = color or 'blue'
        self.led.set_solid_color(solid_color)

        # Hold for duration or indefinitely
        start_time = time.time()
        while not self._should_stop():
            if duration and (time.time() - start_time) >= duration:
                break
            time.sleep(0.1)

    def _pattern_solid_blue(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Solid blue pattern for app"""
        self._pattern_solid(duration, 'blue', **kwargs)

    def _pattern_solid_red(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Solid red pattern for app"""
        self._pattern_solid(duration, 'red', **kwargs)

    def _pattern_solid_green(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Solid green pattern for app"""
        self._pattern_solid(duration, 'green', **kwargs)

    def _pattern_solid_white(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Solid white pattern for app"""
        self._pattern_solid(duration, 'white', **kwargs)

    def _pattern_sleep(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Sleep mode: slow dim blue pulse (6 s per breath, peak ~10 % of the
        strip brightness), updated 10x a second to keep the CPU idle."""
        if not self.led.pixels:
            return
        import math
        base = self.colors.get(color or '', (0, 0, 255))
        period, floor, peak = 6.0, 0.01, 0.10
        start = time.time()
        while not self._should_stop() and (duration is None or time.time() - start < duration):
            phase = ((time.time() - start) % period) / period
            level = floor + (peak - floor) * 0.5 * (1 - math.cos(2 * math.pi * phase))
            self.led.pixels.fill(tuple(max(1, int(c * level)) if c else 0 for c in base))
            self.led.pixels.show()
            time.sleep(0.1)

    def _pattern_ambient(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """
        Ambient breathing pattern - gentle, slow breathing effect
        Much slower than pulse_blue/pulse_green for a calming ambient light
        Called via API command: led pattern=ambient

        Also turns on the blue LED tube for full ambient effect.
        """
        if not self.led.pixels:
            return

        # Turn on blue LED tube for ambient mode
        if self.led:
            try:
                self.led.blue_on()
                self.logger.info("Blue LED tube ON for ambient mode")
            except Exception as e:
                self.logger.warning(f"Could not turn on blue LED: {e}")

        # Use warm white for ambient by default, or specified color
        if color and color in self.colors:
            base_color = self.colors[color]
        else:
            # Warm, soft color for ambient mood
            base_color = (100, 80, 60)  # Warm dim white

        steps = 40  # More steps for smoother breathing
        start_time = time.time()

        while not self._should_stop():
            if duration and (time.time() - start_time) >= duration:
                break

            # Breathe in (very slow fade up) - 2 seconds
            for step in range(steps):
                if self._should_stop():
                    return

                brightness = step / steps
                dimmed_color = tuple(int(c * brightness) for c in base_color)
                self.led.pixels.fill(dimmed_color)
                self.led.pixels.show()
                time.sleep(0.05)

            # Breathe out (very slow fade down) - 2 seconds
            for step in range(steps, 0, -1):
                if self._should_stop():
                    return

                brightness = step / steps
                dimmed_color = tuple(int(c * brightness) for c in base_color)
                self.led.pixels.fill(dimmed_color)
                self.led.pixels.show()
                time.sleep(0.05)

            # Brief pause at minimum brightness
            time.sleep(0.3)

    def _pattern_warning(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Warning pattern - fast orange/red flash, auto-stops after 3 seconds"""
        if not self.led.pixels:
            return

        orange = (255, 165, 0)
        red = (255, 0, 0)
        # Default to 3 seconds if no duration specified
        max_duration = duration if duration else 3.0
        start_time = time.time()

        while not self._should_stop():
            if (time.time() - start_time) >= max_duration:
                break

            self.led.pixels.fill(orange)
            self.led.pixels.show()
            time.sleep(0.15)

            if self._should_stop():
                break

            self.led.pixels.fill(red)
            self.led.pixels.show()
            time.sleep(0.15)

        self.led.pixels.fill((0, 0, 0))
        self.led.pixels.show()

    # ========== NETWORK CANCEL (power-button long press) ==========
    # The only other cue is the AP voice line, which is silent when the
    # volume is down and only plays once the hotspot is up (10-20 s after the
    # 5 s hold). These give a volume-independent "you can let go now".

    NET_CANCEL_MIN_FLASH_S = 2.0   # visible even when the AP was already up
    NET_CANCEL_DONE_HOLD_S = 5.0   # solid cyan once the hotspot is up

    def _pattern_network_cancel(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Fast cyan flash: long press accepted, switching to the hotspot."""
        if not self.led.pixels:
            return
        cyan = self.colors['cyan']
        max_duration = duration if duration else 60.0   # never flash forever
        start_time = time.time()
        while not self._should_stop() and (time.time() - start_time) < max_duration:
            self.led.pixels.fill(cyan)
            self.led.pixels.show()
            time.sleep(0.12)
            if self._should_stop():
                break
            self.led.pixels.fill((0, 0, 0))
            self.led.pixels.show()
            time.sleep(0.12)

    def _pattern_network_cancel_done(self, duration: Optional[float], color: Optional[str], **kwargs) -> None:
        """Solid cyan: the hotspot is up."""
        if not self.led.pixels:
            return
        cyan = self.colors['cyan']
        hold = duration if duration else self.NET_CANCEL_DONE_HOLD_S
        start_time = time.time()
        while not self._should_stop() and (time.time() - start_time) < hold:
            self.led.pixels.fill(cyan)   # re-sent: see _hold_solid
            self.led.pixels.show()
            time.sleep(0.3)

    def begin_network_cancel(self) -> Tuple[str, Optional[str]]:
        """Start the 'long press accepted' flash.

        Returns the (pattern, color) that was showing, for end_network_cancel
        to put back.
        """
        previous = (self.current_pattern, self.current_color)
        if previous[0] in ('network_cancel', 'network_cancel_done'):
            previous = ('idle', None)
        self._net_cancel_started = time.time()
        self.set_pattern('network_cancel')
        return previous

    def end_network_cancel(self, ok: bool, previous: Tuple[str, Optional[str]],
                           sleep=time.sleep) -> None:
        """Finish the cue: solid cyan when the hotspot is up, the warning
        flash when it failed, then back to what was showing before.

        Blocks for the length of the cue — call it from a worker thread. If
        anything else took the strip in the meantime (mode change, app), it
        keeps it: we only ever replace our own patterns.
        """
        if self.current_pattern != 'network_cancel':
            return
        remaining = self.NET_CANCEL_MIN_FLASH_S - (time.time() - self._net_cancel_started)
        if remaining > 0:
            sleep(remaining)
            if self.current_pattern != 'network_cancel':
                return

        if ok:
            result, hold = 'network_cancel_done', self.NET_CANCEL_DONE_HOLD_S
        else:
            result, hold = 'warning', 3.0
        self.set_pattern(result, duration=hold)
        sleep(hold + 0.3)
        if self.current_pattern != result:
            return
        pattern, color = previous
        self.set_pattern(pattern if pattern in self.patterns else 'idle', color=color)

    # ========== END API CONVENIENCE PATTERNS ==========

    def _on_system_event(self, event) -> None:
        """Handle system events to update LED patterns"""
        if event.subtype == 'mode_transition':
            # Check if manual override is active
            if self.manual_override_active:
                if time.time() > self.manual_override_timeout:
                    self.manual_override_active = False
                    self.logger.info("LED manual override expired")
                else:
                    self.logger.debug("LED mode change ignored - manual override active")
                    return

            # Automatically update LED pattern when system mode changes
            new_mode = event.data.get('to_mode')
            if new_mode:
                self._update_led_for_system_mode(new_mode)

        elif event.subtype == 'blue_led_control':
            # Handle Xbox controller blue LED commands
            if self.led_initialized and self.led:
                action = event.data.get('action')
                if action == 'on':
                    success = self.led.blue_on()
                    self.logger.debug(f"Blue LED ON via event bus: {success}")
                elif action == 'off':
                    success = self.led.blue_off()
                    self.logger.debug(f"Blue LED OFF via event bus: {success}")
            else:
                self.logger.error("Blue LED control failed - LED not initialized")

    def _update_led_for_system_mode(self, system_mode: str) -> None:
        """Update LED pattern based on system mode"""
        # Handle both uppercase and lowercase mode names
        mode_to_led_pattern = {
            'idle': 'idle',
            'detection': 'searching',
            'vigilant': 'searching',
            'manual': 'manual_rc',
            'photography': 'dog_detected',
            'emergency': 'error',
            'shutdown': 'off',
            # Also support uppercase versions
            'IDLE': 'idle',
            'DETECTION': 'searching',
            'VIGILANT': 'searching',
            'MANUAL': 'manual_rc',
            'PHOTOGRAPHY': 'dog_detected',
            'EMERGENCY': 'error',
            'SHUTDOWN': 'off'
        }

        pattern = mode_to_led_pattern.get(system_mode, 'idle')
        self.logger.info(f"System mode changed to {system_mode}, setting LED pattern: {pattern}")
        self.set_pattern(pattern)

    def check_blue_led_commands(self) -> None:
        """Check for blue LED commands from Xbox controller API"""
        try:
            import os
            command_file = '/tmp/treatbot/blue_led_command.txt'

            if os.path.exists(command_file):
                # Check if file was modified since last check
                stat = os.stat(command_file)
                if stat.st_mtime > self.last_command_check:
                    self.last_command_check = stat.st_mtime

                    with open(command_file, 'r') as f:
                        command = f.read().strip()

                    if command == 'ON' and self.led and self.led_initialized:
                        success = self.led.blue_on()
                        self.logger.debug(f"Blue LED ON executed: {success}")
                    elif command == 'OFF' and self.led and self.led_initialized:
                        success = self.led.blue_off()
                        self.logger.debug(f"Blue LED OFF executed: {success}")

                    # Clear the command file
                    os.remove(command_file)

        except Exception as e:
            pass  # Ignore errors, this is just a helper

    def cleanup(self) -> None:
        """Clean shutdown"""
        self._stop_current_pattern()
        if self.led:
            self.led.set_solid_color('off')
            # Blue LED controlled separately by Xbox controller X button
        self.logger.info("LED service cleaned up")


# Global LED service instance
_led_instance = None
_led_lock = threading.Lock()

def get_led_service() -> LedService:
    """Get the global LED service instance (singleton)"""
    global _led_instance
    if _led_instance is None:
        with _led_lock:
            if _led_instance is None:
                _led_instance = LedService()
    return _led_instance