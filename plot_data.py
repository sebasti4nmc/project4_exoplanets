import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

data = pd.read_csv('mystery_system.csv')
data.columns = data.columns.str.strip().str.lstrip('#').str.strip()
print(data.head())
uncertainty = data['sigma_ms']

plt.figure(figsize=(8, 4.5))
#plt.plot(data['t_days'], data['v_ms'], marker='o', linestyle='-', markersize=4)
plt.errorbar(data['t_days'], data['v_ms'], yerr=uncertainty, fmt='o', markersize=4)
plt.xlabel('Time [days]')
plt.ylabel('Stellar radial velocity [m/s]')
plt.title('Radial velocity of target star')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
plt.close()

# === Part B ===
from matplotlib.cbook import file_requires_unicode
# make dataframe
df = pd.DataFrame(data)

max_period = df['t_days'].max()

N = len(df)
v_centered = df['v_ms'] - df['v_ms'].mean()
d = (v_centered).to_numpy()
t = (df['t_days']).to_numpy()

T = max_period
df = 1.0 / (4.0 * T)
f_min = 1.0 / (2.0 * T)
f_max = 1.0 / 4.0
freqs = np.arange(f_min, f_max, df)
min_period = 1.0 / f_max

angles = 2 * np.pi * t[:, None] * freqs[None, :]
cos_angles = np.cos(angles)
sin_angles = np.sin(angles)

# Corrected: dimensions passed as a tuple
G = np.empty((len(t), 2 * len(freqs)))
G[:, 0::2] = cos_angles
G[:, 1::2] = sin_angles
#print(G)

lstsq = np.linalg.lstsq(G,d,rcond=None)
coeffs = lstsq[0]

# Calculate the amplitude for each frequency: sqrt(A_cos^2 + B_sin^2)
cos_coeffs = coeffs[0::2]
sin_coeffs = coeffs[1::2]
amplitudes = np.sqrt(cos_coeffs**2 + sin_coeffs**2)
max_amplitude = np.max(amplitudes)

# plot amplitude spectrum
plt.figure(figsize=(8, 4.5))
plt.plot(freqs, amplitudes, marker='o', linestyle='-', markersize=4)
plt.axhline(y=max_amplitude, color='r', linestyle='--', label=f'Maximum Amplitude = {max_amplitude:.2f}')
plt.xlabel('Frequency [1/days]')
plt.ylabel('Amplitude')
plt.title('Amplitude spectrum of radial velocity')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
plt.close()
