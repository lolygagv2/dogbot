#!/usr/bin/env python3
"""TMC2209 coil connection check: N dispense-direction moves with the robot's own dispenser
settings, reading DRV_STATUS during each move and reporting per coil how often the driver
saw it as open (no current = broken/loose wire) and any short/overtemp flag.

Run with treatbot.service STOPPED (it owns the UART and the stepper pins):
    sudo systemctl stop treatbot
    env_new/bin/python tests/hardware/test_tmc2209_coil_check.py [moves] [pause_s]
    sudo systemctl start treatbot

Reading: open 0-2 of N per coil = connected. Roughly half or all = loose or broken wire.
Bit map per TMC2209 datasheet DRV_STATUS: otpw 0, ot 1, s2ga 2, s2gb 3, s2vsa 4, s2vsb 5,
ola 6, olb 7, CS_ACTUAL 16-20. (The older tests/hardware/tmc_diag_live.py and
test_tmc2209_diag.py read ola/olb from bits 29/30, which is wrong.)
Stops at once and disables the driver on any short or overtemp flag.
Touches only GPIO12 STEP, GPIO16 DIR, GPIO24 EN and /dev/ttyAMA0.
"""
import os
import struct
import sys
import time

import lgpio
import serial

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from config.config_loader import get_config  # noqa: E402

STEP, DIR, EN = 12, 16, 24
MRES = {256: 0, 128: 1, 64: 2, 32: 3, 16: 4, 8: 5, 4: 6, 2: 7, 1: 8}


def crc(data):
    c = 0
    for b in data:
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if (c >> 7) ^ (b & 1) else (c << 1) & 0xFF
            b >>= 1
    return c


def main():
    moves = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    pause = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    d = get_config().dispenser
    steps, half = d.steps_per_slot, 0.004          # refill_step speed
    spread = d.chopper_mode == 'spreadcycle'
    print(f"settings: steps_per_slot={steps} microstepping={d.microstepping} irun={d.irun} "
          f"chopper={d.chopper_mode} shaft_invert={d.shaft_invert} direction_invert={d.direction_invert}", flush=True)

    u = serial.Serial('/dev/ttyAMA0', 115200, timeout=0.05)

    def wr(reg, val):
        dg = bytes([0x05, 0x00, reg | 0x80]) + struct.pack('>I', val)
        u.write(dg + bytes([crc(dg)])); time.sleep(0.005); u.reset_input_buffer()

    def rd(reg):
        u.reset_input_buffer()
        dg = bytes([0x05, 0x00, reg]); u.write(dg + bytes([crc(dg)])); time.sleep(0.01)
        r = u.read(12)
        return struct.unpack('>I', r[7:11])[0] if len(r) >= 12 else None

    h = lgpio.gpiochip_open(0)
    dirlvl = 0 if getattr(d, "direction_invert", False) else 1   # dispense direction, as the service sets it
    for p, v in ((STEP, 0), (DIR, dirlvl), (EN, 1)):
        lgpio.gpio_claim_output(h, p, v)
    try:
        wr(0x01, 0x07)                                # clear latched GSTAT (reset/drv_err/uv_cp)
        wr(0x00, 0x81 | (0x10 if d.shaft_invert else 0) | (0x04 if spread else 0))
        wr(0x10, (6 << 16) | (d.irun << 8) | d.ihold)
        wr(0x6C, (MRES.get(d.microstepping, 5) << 24) | 0x53)
        wr(0x11, 20)
        for n in range(1, moves + 1):
            lgpio.gpio_write(h, EN, 0); time.sleep(0.05)
            ola = olb = reads = 0
            for i in range(steps):
                lgpio.gpio_write(h, STEP, 1); time.sleep(half)
                lgpio.gpio_write(h, STEP, 0); time.sleep(half)
                if i % 15 == 7:
                    v = rd(0x6F)
                    if v is None:
                        continue
                    reads += 1; ola += (v >> 6) & 1; olb += (v >> 7) & 1
                    if v & 0x3F:                      # otpw, ot, s2ga, s2gb, s2vsa, s2vsb
                        lgpio.gpio_write(h, EN, 1)
                        print(f"{time.strftime('%T')} move {n}: SHORT/OVERTEMP DRV_STATUS=0x{v:08x} "
                              f"-> driver OFF, stopped", flush=True)
                        return 2
            lgpio.gpio_write(h, EN, 1)
            verdict = 'connected' if max(ola, olb) <= max(2, reads // 5) else 'LOOSE/BROKEN WIRE'
            print(f"{time.strftime('%T')} move {n}: coil A open {ola}/{reads}, coil B open {olb}/{reads} "
                  f"-> {verdict}", flush=True)
            if n < moves:
                time.sleep(pause)
        print(f"GSTAT after: {rd(0x01)}", flush=True)
        return 0
    finally:
        lgpio.gpio_write(h, EN, 1)
        lgpio.gpiochip_close(h)
        u.close()


if __name__ == '__main__':
    sys.exit(main())
