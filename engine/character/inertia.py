"""Deterministic first-order motion inertia for scalar animation channels."""
import math


def smooth_channel(previous, target, delta_time, response=12.0):
    values=(previous,target,delta_time,response)
    if not all(math.isfinite(float(v)) for v in values) or delta_time<0 or response<0:
        raise ValueError("invalid inertia inputs")
    alpha=1.0-math.exp(-response*delta_time)
    return float(previous)+(float(target)-float(previous))*alpha


def smooth_angles(previous, target, delta_time, response=12.0):
    result={}
    for name,value in target.items():
        old=float(previous.get(name,value))
        delta=(float(value)-old+math.pi)%(2*math.pi)-math.pi
        result[name]=old+delta*(1.0-math.exp(-response*delta_time))
    return result
