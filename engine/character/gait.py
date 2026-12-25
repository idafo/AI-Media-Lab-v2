"""Deterministic procedural gait phase and foot target generation."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GaitConfig:
    stride_length: float = 0.6
    step_height: float = 0.16
    cycle_duration: float = 1.0
    stance_ratio: float = 0.62

    def __post_init__(self):
        if not all(math.isfinite(float(v)) for v in (self.stride_length,self.step_height,self.cycle_duration,self.stance_ratio)):
            raise ValueError("gait values must be finite")
        if self.stride_length < 0 or self.step_height < 0 or self.cycle_duration <= 0 or not 0 < self.stance_ratio < 1:
            raise ValueError("invalid gait configuration")


def evaluate_gait(time_seconds, config=GaitConfig(), *, origin=(0.0,0.0)):
    if not math.isfinite(float(time_seconds)) or len(origin)!=2:
        raise ValueError("time and origin must be valid")
    phase=(float(time_seconds)%config.cycle_duration)/config.cycle_duration
    half=0.5
    feet={}
    for side,offset in (("left",0.0),("right",half)):
        p=(phase+offset)%1.0
        stance=p < config.stance_ratio
        if stance:
            u=p/config.stance_ratio
            x=(0.5-u)*config.stride_length
            y=0.0
        else:
            u=(p-config.stance_ratio)/(1.0-config.stance_ratio)
            x=(-0.5+u)*config.stride_length
            y=config.step_height*math.sin(math.pi*u)
        feet[side]={"target":(float(origin[0])+x,float(origin[1])+y),
                    "phase":p,"stance":stance,"swing":not stance}
    return {"phase":phase,"feet":feet}
