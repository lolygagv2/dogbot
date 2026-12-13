#!/usr/bin/env python3
"""NeoPixel strip counting test: find the LED where the strip stops working.

Pattern (same SPI driver and LED count as the service):
  LED 1          GREEN  (start of strip)
  every 10th LED WHITE  (10, 20, 30 ...) -- count these
  every 50th LED YELLOW (50, 100, 150)   -- replaces the white marker
  last LED       RED    (= NEOPIXEL_COUNT, 165)
  all others     dim BLUE

How to read it:
  stops abruptly at LED N  -> LED N (or the joint after it) is not passing data on
  far end fades / turns orange -> voltage drop, inject 5 V + GND further along
  red LED visible and strip continues dark after it -> strip is longer than the count

Run with treatbot.service STOPPED (the LED service would overwrite the pattern):
    sudo systemctl stop treatbot
    env_new/bin/python tests/hardware/test_led_strip_count.py [hold_seconds] [brightness]
    sudo systemctl start treatbot
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from config.settings import SystemSettings  # noqa: E402
from core.hardware.led_controller import NeoPixelSPI  # noqa: E402


def main():
    hold = float(sys.argv[1]) if len(sys.argv) > 1 else 90
    bright = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    n = SystemSettings.NEOPIXEL_COUNT
    px = NeoPixelSPI(n, brightness=bright)
    try:
        for i in range(n):
            num = i + 1
            if num == 1:
                c = (0, 255, 0)
            elif num == n:
                c = (255, 0, 0)
            elif num % 50 == 0:
                c = (255, 180, 0)
            elif num % 10 == 0:
                c = (255, 255, 255)
            else:
                c = (0, 0, 40)
            px[i] = c
        px.show()
        print(f"{time.strftime('%T')} pattern on: {n} LEDs, brightness {bright}, holding {hold:.0f}s", flush=True)
        time.sleep(hold)
    finally:
        px.fill((0, 0, 0))
        px.show()
        px.deinit()
        print(f"{time.strftime('%T')} LEDs off", flush=True)


if __name__ == '__main__':
    main()
