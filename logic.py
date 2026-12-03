# import numpy as np
# import matplotlib.pyplot as plt

# runs = 1
# steps_per_sec = 100
# total_time = 2
# dt = 1/steps_per_sec

# a = 1.8
# b = 3.0

# (xl, xu) = (-0.5, 1.3) #NOR vs. NAND
# def g(x):
#     if x<xl:
#         return xl
#     elif x>xu:
#         return xu
#     else:
#         return x

# def one_signal_dynamics(x0, D, signal, rng):
#     pos = np.zeros(steps_per_sec)
#     pos[0] = x0 # initial condn.
#     noise = rng.standard_normal(steps_per_sec)
#     for i in range(steps_per_sec-1):
#         pos[i+1] = pos[i] + (-a*pos[i] + b*g(pos[i]) + signal + D*noise[i])*dt
#     return pos[1:]

# # D = np.linspace(0, 1.5, runs)
# D = 1
# for i in range(runs):
#     rng = np.random.default_rng(42+i)
#     signals = random_signal(total_time, rng)

#     time = np.linspace(0, total_time, total_time*steps_per_sec+1)
#     x = [0]

#     for t in range(total_time):
#         x.append(one_signal_dynamics(x[steps_per_sec*t], D, signals[t], rng))

#     plt.plot(time, x)
#     plt.show()
    

# ______________


# with some help and changes from gemini ---
# import numpy as np
# import matplotlib.pyplot as plt

# steps_per_unit = 100
# signal_duration = 250.0   # Hold each logic input longer so state settles & switches
# num_signals = 15
# total_time = num_signals * signal_duration
# dt = 1 / steps_per_unit
# steps_per_signal = int(signal_duration * steps_per_unit)

# a = 1.8
# b = 3.0
# gate = "NOR"

# # xl < 0 < xu
# if gate == "NOR":
#     xl, xu = -1.3, 0.5  
# elif gate == "NAND":
#     xl, xu = -0.5, 1.3 

# def g(x):
#     return np.clip(x, xl, xu)

# def one_signal_dynamics(x0, D, signal, rng):
#     pos = np.zeros(steps_per_signal + 1)
#     pos[0] = x0
#     noise = rng.standard_normal(steps_per_signal)
#     sqrt_dt = np.sqrt(dt)
#     for i in range(steps_per_signal):
#         deterministic = (-a * pos[i] + b * g(pos[i]) + signal) * dt
#         stochastic = D * noise[i] * sqrt_dt
#         pos[i + 1] = pos[i] + deterministic + stochastic
#     return pos[1:]

# def random_signal(num_signals, rng):
#     I = rng.integers(0, 2, size=(2, num_signals)) 
#     signals = I.sum(axis=0) - 1.0
#     return I[0], I[1], signals

# D = 0.55
# rng = np.random.default_rng(410)
# # signals = [-1, 0, 0, 1, -1, 0, 1, 0, 1, -1, 0, 0]
# I1, I2, signals = random_signal(num_signals, rng)

# time = np.linspace(0, total_time, num_signals * steps_per_signal + 1)
# x = [0.0]

# for j in range(num_signals):
#     given_signal_pos = one_signal_dynamics(x[steps_per_signal * j], D, signals[j], rng)
#     avg_pos = np.mean(given_signal_pos)
#     x.extend(given_signal_pos)

# fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
# ax1.plot(time, x, lw=0.8)
# ax1.axhline(0, color="gray", ls="--", alpha=0.5)
# ax1.set_ylabel("State x(t)")
# ax1.set_title(f"Logical Stochastic Resonance ({gate}, D={D}, T_pulse={signal_duration})")
# ax1.grid(True, alpha=0.3)

# edges = np.arange(num_signals + 1) * signal_duration
# ax2.stairs(signals, edges, color="tab:orange", lw=1.5)
# ax2.set_ylabel("Signal (I1 + I2)")
# ax2.set_xlabel("Time")
# ax2.set_yticks([-1.0, 0.0, 1.0])
# ax2.grid(True, alpha=0.3)

# plt.tight_layout()
# plt.show()

# _____________
# faster implementation to run the probability checks

import numpy as np
import matplotlib.pyplot as plt

steps_per_unit = 200
signal_duration = 150.0    # Shorter pulses also make high-D switching errors visible
num_signals = 12
trials_per_D = 100
dt = 1.0 / steps_per_unit
sqrt_dt = np.sqrt(dt)
steps_per_signal = int(signal_duration * steps_per_unit)

a, b = 1.8, 3.0
xl, xu = -0.5, 1.3        # NOR gate when logic 1 = (x < 0)

D_values = np.linspace(0.05, 1.5, 50)
P_stay = np.zeros(len(D_values))
P_inst = np.zeros(len(D_values))

rng = np.random.default_rng(67)

for idx, D in enumerate(D_values):
    I = rng.integers(0, 2, size=(2, trials_per_D, num_signals))
    signals = I.sum(axis=0) - 1.0
    expected_nor = 1 - (I[0] | I[1])
    
    x = np.zeros(trials_per_D)
    ok_stay = np.ones(trials_per_D, dtype=bool)
    ok_inst = np.ones(trials_per_D, dtype=bool)
    settle_step = int(0.3 * steps_per_signal)  # Allow initial 30% for transient switching
    
    for j in range(num_signals):
        sig = signals[:, j]
        exp_j = expected_nor[:, j]
        stayed_correct = np.ones(trials_per_D, dtype=bool)
        
        for step in range(steps_per_signal):
            gx = np.clip(x, xl, xu)
            noise = rng.standard_normal(trials_per_D)
            x += (-a * x + b * gx + sig) * dt + D * noise * sqrt_dt
            
            if step >= settle_step:
                stayed_correct &= ((x < 0).astype(int) == exp_j)
                
        ok_stay &= stayed_correct                  # Must stay in target well entire window
        ok_inst &= ((x < 0).astype(int) == exp_j)  # Instantaneous check at end of pulse
        
    P_stay[idx] = np.mean(ok_stay)
    P_inst[idx] = np.mean(ok_inst)

plt.figure(figsize=(8, 4.5))
plt.plot(D_values, P_stay, "o-", lw=1.8, label="Continuous Stay (No Spurious Flips)")
plt.plot(D_values, P_inst, "s--", lw=1.5, alpha=0.85, label="Instantaneous End-of-Pulse Readout")
plt.axvline(1.0, color="gray", ls=":", alpha=0.7)
plt.xlabel("Noise Intensity (D)")
plt.ylabel("Reliability P")
plt.title("Logical Stochastic Resonance (Unfiltered Readout)")
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()