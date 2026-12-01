import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from exo import construct_g, get_data

data = pd.read_csv('mystery_system.csv')
data.columns = data.columns.str.strip().str.lstrip('#').str.strip()
print(data.head())
uncertainty = data['sigma_ms']

d, times, frequencies = get_data('mystery_system.csv')
G = construct_g(frequencies, times)

# Compute least squares fit
lstsq = np.linalg.lstsq(G,d,rcond=None)
coeffs = lstsq[0]
d_fit = G @ coeffs

plt.figure(figsize=(8, 4.5))
plt.errorbar(times, d, yerr=uncertainty, fmt='o', markersize=4, label='Data')
plt.plot(times, d_fit, 'r-', label='Least squares fit')
plt.xlabel('Time [days]')
plt.ylabel('Stellar radial velocity [m/s]')
plt.title('Radial velocity of target star')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# === Part B ===
# from matplotlib.cbook import file_requires_unicode
# # make dataframe
# df = pd.DataFrame(data)

# max_period = df['t_days'].max()

# N = len(df)
# v_centered = df['v_ms'] - df['v_ms'].mean()
# d = (v_centered).to_numpy()
# t = (df['t_days']).to_numpy()

# T = max_period
# df = 1.0 / (4.0 * T)
# f_min = 1.0 / (2.0 * T)
# f_max = 1.0 / 4.0
# freqs = np.arange(f_min, f_max, df)
# min_period = 1.0 / f_max

# angles = 2 * np.pi * t[:, None] * freqs[None, :]
# cos_angles = np.cos(angles)
# sin_angles = np.sin(angles)

# # Corrected: dimensions passed as a tuple
# G = np.empty((len(t), 2 * len(freqs)))
# G[:, 0::2] = cos_angles
# G[:, 1::2] = sin_angles
# #print(G)


