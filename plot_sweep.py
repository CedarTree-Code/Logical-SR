import numpy as np
import matplotlib.pyplot as plt
from lsr_core import get_thresholds, random_signal, one_signal_dynamics

# --- Parameters ---
gate = "NOR"              # "NOR" or "NAND"
steps_per_unit = 100
signal_duration = 50.0
num_signals = 12
trials_per_D = 200

dt = 1.0 / steps_per_unit
steps_per_signal = int(signal_duration * steps_per_unit)
xl, xu = get_thresholds(gate)

# --- Noise Sweep ---
D_values = np.linspace(0.05, 1.4, 56)
P = np.zeros(len(D_values))
rng = np.random.default_rng(67)

for r, D in enumerate(D_values):
    signals, expected = random_signal(trials_per_D, num_signals, gate, rng)
    x = np.zeros(trials_per_D)
    all_correct = np.ones(trials_per_D, dtype=bool)

    for j in range(num_signals):
        x = one_signal_dynamics(
            x, D, signals[:, j], steps_per_signal, dt, xl, xu, rng, record_history=False
        )
        actual_logic = (x < 0).astype(int)
        all_correct &= (actual_logic == expected[:, j])

    P[r] = np.mean(all_correct)

# --- Plot ---
plt.figure(figsize=(8, 4.5))
plt.plot(D_values, P, "-",color="green", lw=1.8, label=f"{gate} Gate")
plt.xlabel("Noise Intensity (D)")
plt.ylabel("Reliability P")
plt.title(f"Logical Stochastic Resonance ({gate} Gate, Instantaneous Readout)")
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()