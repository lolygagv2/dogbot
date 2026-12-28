"""Spin rule v3 (half turn or more, fast). Pure python, no model inside."""
import math
def wrap(d): return (d + 180.0) % 360.0 - 180.0
class SpinRule3:
    def __init__(s, T=1.5, min_len=0.4, tau=0.1, need=180.0, side_n=1, side_cone=45.0, max_gap=0.7,
                 max_box_age=0.5, close_side=0.65, close_area=0.30, quiet=1.5):
        s.T, s.min_len, s.tau, s.need, s.side_n, s.side_cone, s.max_gap = T, min_len, tau, need, side_n, side_cone, max_gap
        s.max_box_age, s.close_side, s.close_area = max_box_age, close_side, close_area
        s.quiet = quiet; s.quiet_until = -1e9
        s.reset()
    def reset(s):
        s.raw = None; s.u = 0.0; s.total = None; s.t_last = None; s.hist = []; s.sides = []; s.run = (0, 0)
    def update(s, t, sin=None, cos=None, box_age=None, box_w=None, box_h=None, dogs=None):
        """One picture. Returns ("turn", degrees) or ("sides", 180) when a spin has just been seen, else None."""
        if t < s.quiet_until: s.reset(); return None                                     # one spin was just counted
        if dogs is not None and dogs >= 2: s.reset(); return None                        # two dogs: never
        if box_w is not None and (max(box_w, box_h) >= s.close_side or box_w * box_h >= s.close_area):
            s.reset(); return None                                                       # too close: never
        if s.t_last is not None and t - s.t_last > s.max_gap: s.reset()
        if sin is None or box_age is None or box_age > s.max_box_age: return None        # no box / old box: not used
        L = math.hypot(sin, cos)
        if L < s.min_len: return None                                                    # unsure: ignored
        ang = math.degrees(math.atan2(sin, cos))
        if s.raw is None: s.total = 0.0
        else:
            s.u += wrap(ang - s.raw)
            g = 1.0 - math.exp(-(t - s.t_last) / s.tau) if s.tau > 0 else 1.0
            s.total += g * (s.u - s.total)
        s.raw = ang; s.t_last = t
        s.hist.append((t, s.total))
        while t - s.hist[0][0] > s.T: s.hist.pop(0)
        out = None
        lo = min(h[1] for h in s.hist); hi = max(h[1] for h in s.hist)
        d = s.total - lo if s.total - lo >= hi - s.total else s.total - hi
        if abs(d) >= s.need: out = ("turn", d)
        if out is None and s.side_n > 0:                                                 # one side, then the OTHER side
            side = 1 if abs(wrap(ang - 90)) <= s.side_cone else (-1 if abs(wrap(ang + 90)) <= s.side_cone else 0)
            s.run = (side, s.run[1] + 1) if side == s.run[0] else (side, 1)
            if side != 0 and s.run[1] >= s.side_n:
                s.sides = [x for x in s.sides if t - x[0] <= s.T]
                if any(x[1] == -side for x in s.sides): out = ("sides", 180.0)
                s.sides.append((t, side))
        if out: s.reset(); s.quiet_until = t + s.quiet
        return out
