import numpy as np

# Default physical parameters
DEFAULT_A = 1.8
DEFAULT_B = 3.0

def get_thresholds(gate):
    """Returns (xl, xu) thresholds for NOR or NAND when Logic 1 = (x < 0)."""
    if gate == "NOR":
        return -0.5, 1.3
    elif gate == "NAND":
        return -1.3, 0.5
    raise ValueError("gate must be 'NOR' or 'NAND'")

def g(x, xl, xu):
    return np.clip(x, xl, xu)

def random_signal(trials, num_signals, gate, rng):
    """Generates random binary inputs I1, I2, combined signal, and target gate output."""
    I = rng.integers(0, 2, size=(2, trials, num_signals))
    signals = I.sum(axis=0) - 1.0
    if gate == "NOR":
        expected = 1 - (I[0] | I[1])
    elif gate == "NAND":
        expected = 1 - (I[0] & I[1])
    else:
        raise ValueError("gate must be 'NOR' or 'NAND'")
    return signals, expected

def fixed_signal(trials_per_D, gate="NOR"):
    # 8-pulse sequence covering all (I1, I2) pairs and all output transitions:
    # Inputs (I1, I2): (0,0), (0,0), (0,1), (1,1), (0,0), (1,0), (1,1), (0,0)
    # Using logic 0 = -0.5, logic 1 = +0.5  -->  I = I1 + I2 in {-1.0, 0.0, +1.0}
    I_seq = np.array([-1.0, -1.0,  0.0,  1.0, -1.0,  0.0,  1.0, -1.0])

    if gate == "NOR":
        exp_seq = np.array([1, 1, 0, 0, 1, 0, 0, 1])
    elif gate == "NAND":
        exp_seq = np.array([1, 1, 1, 0, 1, 1, 0, 1])
    else:
        raise ValueError("gate must be 'NOR' or 'NAND'")

    signals = np.tile(I_seq, (trials_per_D, 1))
    expected = np.tile(exp_seq, (trials_per_D, 1))
    return signals, expected

def one_signal_dynamics(x0, D, signal, steps, dt, xl, xu, rng, a=DEFAULT_A, b=DEFAULT_B):
    """Integrates one logic pulse using Euler-Maruyama."""
    x = np.array(x0, dtype=float, copy=True)
    sqrt_dt = np.sqrt(dt)

    segment = np.zeros((steps, *x.shape))
    for i in range(steps):
        noise = rng.standard_normal(x.shape)
        x += (-a * x + b * g(x, xl, xu) + signal) * dt + D * noise * sqrt_dt
        segment[i] = x
    return segment
    
