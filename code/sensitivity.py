"""Sensitivity of each sensor to each rotation in mm/deg (Table II).
For each single-axis training recording, the slope of the linear fit between the conditioned
distance of every zone and the reference angle is computed on valid, unclipped returns.
The sensitivity of a sensor is the median absolute slope of its eight most responsive zones.
The two recordings of each axis are averaged. Usage: python sensitivity.py"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, D
SENSORS = ['Up', 'Back', 'Left', 'Right']   # columns p1, p2, pL, pR
def sens(path, axis):
    raw = pd.read_csv(path); df, prox = load(path, zero=True, clip=True)
    sl = []
    for c in prox:
        m = (raw[c].values > 0) & (raw[c].values < 300)
        sl.append(abs(np.polyfit(df[axis].values[m], df[c].values[m], 1)[0]) if m.sum() > 10 else 0.0)
    sl = np.array(sl).reshape(4, 16)
    return np.array([np.median(np.sort(s)[-8:]) for s in sl])
for axis in ['pitch', 'roll', 'yaw']:
    s = np.mean([sens(f'{D}/training/only_{axis}{k}.csv', axis) for k in ('', '_2')], axis=0)
    print(f'{axis:6s}', '  '.join(f'{n} {v:.2f}' for n, v in zip(SENSORS, s)))
