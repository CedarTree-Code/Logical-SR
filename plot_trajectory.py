import numpy as np
import matplotlib.pyplot as plt
from lsr_core import get_thresholds, random_signal, one_signal_dynamics

# --- Parameters ---
gate = "NOR"              # "NOR" or "NAND"
D = 0.6
steps_per_unit = 100
signal_duration = 300.0
num_signals = 12

dt = 1.0 / steps_per_unit
steps_per_signal = int(signal_duration * steps_per_unit)
xl, xu = get_thresholds(gate)

# --- Simulation ---
seed = 72
rng = np.random.default_rng(seed)
signals, expected = random_signal(1, num_signals, gate, rng)
signals = signals[0] # turns shape from (1, 12) to (12)

total_time = num_signals * signal_duration
time = np.linspace(0, total_time, num_signals * steps_per_signal + 1)
x_trace = [0.0]

for j in range(num_signals):
    segment = one_signal_dynamics(
        x_trace[-1], D, signals[j], steps_per_signal, dt, xl, xu, rng, record_history=True
    )
    x_trace.extend(segment)

# --- Plot ---
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
ax1.plot(time, x_trace, lw=0.8)
ax1.axhline(0, color="gray", ls="--", alpha=0.5)
ax1.set_ylabel("state (x(t))")
# ax1.set_yticks([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
ax1.set_title(f"Logical Stochastic Resonance ({gate}, D={D}, pulse_width={signal_duration}, seed={seed})")
ax1.grid(True, alpha=0.3)

edges = np.arange(num_signals + 1) * signal_duration
ax2.stairs(signals, edges, color="red", lw=1.5)
ax2.set_ylabel("signal (I = I1 + I2)")
ax2.set_xlabel("time (t)")
ax2.set_yticks([-1.0, 0.0, 1.0])
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()