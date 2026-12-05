import numpy as np
import matplotlib.pyplot as plt
from lsr_core import get_thresholds, random_signal, fixed_signal, one_signal_dynamics

# --- Parameters ---
gate = "NOR"
steps_per_unit = 100
signal_duration = 300.0 
num_signals = 12 
transient_percent = 30
trials_per_D = 200

dt = 1.0 / steps_per_unit
steps_per_signal = int(signal_duration * steps_per_unit)
transient = int(transient_percent/100 * steps_per_signal)  
xl, xu = get_thresholds(gate)

# --- Noise Sweep ---
D_values = np.linspace(0.05, 1.4, 56)
P_strict = np.zeros(len(D_values))
P_inst = np.zeros(len(D_values))
P_avg = np.zeros(len(D_values))
seed = 72
rng = np.random.default_rng(seed)

# signals, expected = fixed_signal(trials_per_D, gate)

for r, D in enumerate(D_values):
    signals, expected = random_signal(trials_per_D, num_signals, gate, rng)
    x_curr = np.zeros(trials_per_D)
    strict_correct = np.ones(trials_per_D, dtype=bool)
    inst_correct = np.ones(trials_per_D, dtype=bool)
    avg_correct = np.ones(trials_per_D, dtype=bool)

    for j in range(num_signals):
        x_hist = one_signal_dynamics(
            x_curr, D, signals[:, j], steps_per_signal, dt, xl, xu, rng
        )
        x_curr = x_hist[-1]

        eval_win = x_hist[transient:]
        always_one = np.all(eval_win < 0, axis=0)
        always_zero = np.all(eval_win >= 0, axis=0)

        strict_correct &= np.where(expected[:, j] == 1, always_one, always_zero)
        inst_correct &= ((x_curr < 0).astype(int) == expected[:, j])
        avg_correct &= ((np.mean(eval_win, axis=0) < 0).astype(int) == expected[:, j])

    P_strict[r] = np.mean(strict_correct)
    P_inst[r] = np.mean(inst_correct)
    P_avg[r] = np.mean(avg_correct)

# --- Plot ---
plt.figure(figsize=(8.5, 4.8))
plt.plot(D_values, P_strict, "o-", color="red", lw=2.0, markersize=4, label="All Readouts match")
plt.plot(D_values, P_inst, "-", color="green", lw=1.5, label="End Readout matches")
plt.plot(D_values, P_avg, "--", color="purple", lw=1.5, label="Average Readout matches")

plt.xlabel("Noise Intensity (D)")
plt.ylabel("Reliability P") 
plt.title(f"{gate} Gate: Reliability (transient {transient_percent}% of signal ignored, pulse_width={signal_duration}, trials_per_D={trials_per_D},  seed={seed})")
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()