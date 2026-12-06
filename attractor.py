import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def rossler(t, state, a=0.2, b=0.2, c=5.7):
    x, y, z = state
    return [-y - z, x + a*y, b + z*(x - c)]

def lorenz(t, state, sigma=10, beta=2.67, rho=28):
    x, y, z = state
    return [sigma*(y - x), x*(rho - z) - y, x*y - beta*z]

attractor = "Lorenz"
# attractor = "Rossler"

# Integrate ODE on a uniform grid
dt = 0.01
t_eval = np.arange(0, 500, dt)

if attractor == "Rossler":
    sol = solve_ivp(rossler, (0, 500), [0.1, 0.0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-11)
elif attractor == "Lorenz":
    sol = solve_ivp(lorenz, (0, 500), [0.1, 0.0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-11)

# Discard initial transient (first 100 time units)
idx = 10000
t = sol.t[idx:]
signals = [sol.y[0, idx:], sol.y[1, idx:], sol.y[2, idx:]]
labels = ['x(t)', 'y(t)', 'z(t)']
colors = ['#1f77b4', '#2ca02c', '#d62728']

# Create 3x2 grid: Time series on left, Linear FFT on right
fig = plt.figure(figsize=(13, 9))
win = np.hanning(len(t))
freqs = np.fft.rfftfreq(len(t), d=dt)

for i, (sig, label, color) in enumerate(zip(signals, labels, colors)):
    # Left column: Time series (only plot last 100 time units so oscillations are readable)
    ax_time = fig.add_subplot(3, 2, 2 * i + 1)
    ax_time.plot(t[-10000:], sig[-10000:], lw=1.0, color=color)
    ax_time.set_title(f'{label} vs. Time')
    ax_time.set_xlabel('time (t)')
    ax_time.set_ylabel(label)
    ax_time.grid(True, alpha=0.3)

    # Right column: FFT magnitude
    sig_centered = sig - np.mean(sig)
    fft_mag = np.abs(np.fft.rfft(sig_centered * win)) / len(sig_centered)

    ax_fft = fig.add_subplot(3, 2, 2 * i + 2)
    ax_fft.plot(freqs, fft_mag, lw=1.0, color=color)
    ax_fft.set_xlim(0, 3.0)
    ax_fft.set_title(f'FFT of {label}')
    ax_fft.set_xlabel('frequency (Hz)')
    ax_fft.set_ylabel('Amplitude')
    ax_fft.grid(True, alpha=0.3)

plt.tight_layout()

# Separate figure for the 3D trajectory
fig3d = plt.figure(figsize=(7, 6))
ax3d = fig3d.add_subplot(1, 1, 1, projection='3d')
ax3d.plot(signals[0], signals[1], signals[2], lw=0.5, color='#1f77b4', alpha=0.85)
ax3d.set_title(f'3D {attractor} Attractor')
ax3d.set_xlabel('x(t)')
ax3d.set_ylabel('y(t)')
ax3d.set_zlabel('z(t)')

plt.show()
