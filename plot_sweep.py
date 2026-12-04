import numpy as np
import matplotlib.pyplot as plt
from lsr_core import get_thresholds, random_signal, one_signal_dynamics

# --- Parameters ---
gate = "NOR"              # "NOR" or "NAND"
steps_per_unit = 100
signal_duration = 150.0
num_signals = 12
trials_per_D = 300

dt = 1.0 / steps_per_unit
steps_per_signal = int(signal_duration * steps_per_unit)
half_step = steps_per_signal // 2
xl, xu = get_thresholds(gate)

# --- Noise Sweep ---
seed = 67
D_values = np.linspace(0.05, 1.4, 56)
P_avg = np.zeros(len(D_values))
P_inst = np.zeros(len(D_values))
P_rand = np.zeros(len(D_values))
rng = np.random.default_rng(seed)

for r, D in enumerate(D_values):
    signals, expected = random_signal(trials_per_D, num_signals, gate, rng)
    x_curr = np.zeros(trials_per_D)
    avg_correct = np.ones(trials_per_D, dtype=bool)
    inst_correct = np.ones(trials_per_D, dtype=bool)
    rand_correct = np.ones(trials_per_D, dtype=bool)

    for j in range(num_signals):
        x_hist = one_signal_dynamics(
            x_curr, D, signals[:, j], steps_per_signal, dt, xl, xu, rng
        )
        x_curr = x_hist[-1]

        second_half = x_hist[half_step:]

        # Pick a random time index in the second half independently for each trial
        rand_idx = rng.integers(0, second_half.shape[0], size=trials_per_D)
        rand_samples = second_half[rand_idx, np.arange(trials_per_D)]

        # Axis = 0 required to average correctly 
        avg_logic = (np.mean(second_half, axis=0) < 0).astype(int)
        inst_logic = (x_curr < 0).astype(int)
        rand_logic = (rand_samples < 0).astype(int)

        avg_correct &= (avg_logic == expected[:, j])
        inst_correct &= (inst_logic == expected[:, j])
        rand_correct &= (rand_logic == expected[:, j])

    P_avg[r] = np.mean(avg_correct)
    P_inst[r] = np.mean(inst_correct)
    P_rand[r] = np.mean(rand_correct) 

# --- Plot All Three on One Figure ---
plt.figure(figsize=(8.5, 4.8))
plt.plot(D_values, P_inst, "o-", color="green", lw=1.8, markersize=4, label="Instantaneous Readout (End)")
plt.plot(D_values, P_avg, "s-", color="purple", lw=1.8, markersize=4, label="Second-Half Average Readout")
plt.plot(D_values, P_rand, "d-", color="red", lw=1.8, markersize=4, label="Second-Half Random Readout")
plt.axvline(1.0, color="gray", ls=":", alpha=0.7)

plt.xlabel("Noise Intensity (D)")
plt.ylabel("Reliability P")
plt.title(f"Logical Stochastic Resonance ({gate} Gate: Readout Comparison, seed = {seed})")
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
