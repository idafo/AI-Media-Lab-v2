"""Smooth, bounded support-weight transfer for alternating gait."""
import math


def evaluate_weight_transfer(time_seconds, cycle_duration=1.0, *, support_bias=0.0):
    values=(time_seconds,cycle_duration,support_bias)
    if not all(math.isfinite(float(v)) for v in values) or cycle_duration<=0 or not -1<=support_bias<=1:
        raise ValueError("invalid weight-transfer inputs")
    phase=(float(time_seconds)%cycle_duration)/cycle_duration
    left=0.5+0.5*math.cos(2*math.pi*phase)
    left=0.5+(left-0.5)*(1.0-abs(support_bias))
    left=max(0.0,min(1.0,left+0.5*support_bias))
    return {"left":left,"right":1.0-left,"phase":phase}
