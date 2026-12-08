import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cbook import file_requires_unicode

# === Part A ===

def load_data(file):
  data = pd.read_csv(file)
  data.columns = data.columns.str.strip().str.lstrip('#').str.strip()
  #print(data.head())
  return data

def plot_data(data):
  # use standard deviations from csv
  uncertainty = data['sigma_ms']

  plt.figure(figsize=(8, 4.5))
  plt.errorbar(data['t_days'], data['v_ms'], yerr=uncertainty, fmt='o', markersize=4)
  plt.xlabel('Time [days]')
  plt.ylabel('Stellar radial velocity [m/s]')
  plt.title('Radial velocity of target star')
  plt.grid(True, alpha=0.3)
  plt.tight_layout()
  plt.show()
  plt.close()

# === Part B ===

def collect_freqs(t, min_period, max_period):
  df = 1.0 / (4.0 * max_period)
  f_min = 1.0 / (2.0 * max_period)
  f_max = 1.0 / (min_period)
  freqs = np.arange(f_min, f_max, df)
  return freqs

def build_G_matrix(t, freqs):
  angles = 2 * np.pi * t[:, None] * freqs[None, :]
  cos_angles = np.cos(angles)
  sin_angles = np.sin(angles)

  G = np.empty((len(t), 2 * len(freqs)))
  G[:, 0::2] = cos_angles
  G[:, 1::2] = sin_angles
  return G

def compute_amplitudes(G, d):
  lstsq = np.linalg.lstsq(G,d,rcond=None)
  coeffs = lstsq[0]

  # Calculate the amplitude for each frequency: sqrt(A_cos^2 + B_sin^2)
  cos_coeffs = coeffs[0::2]
  sin_coeffs = coeffs[1::2]
  amplitudes = np.sqrt(cos_coeffs**2 + sin_coeffs**2)
  max_amplitude = np.max(amplitudes)
  return amplitudes, max_amplitude

def amplitude_spectrum(freqs, amplitudes, max_amplitude):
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

def calculate_cond_num(G):
  U, S, Vt = np.linalg.svd(G, full_matrices=False)
  sigma = np.diag(S)
  sigma_max = np.max(sigma)
  sigma_min = np.min(sigma[sigma != 0]) # nonzero value
  cond_num = sigma_max / sigma_min # condition number
  return U, S, Vt, cond_num, sigma_max, sigma_min

# === Part C ===

def solve_ridge(G, d):
  lam = 0.1
  M = G.shape[1]
  I = np.identity(M)
  # solve the normal equations
  A = G.T @ G + lam * I
  b = G.T @ d
  m = np.linalg.solve(A, b)
  # argument minimum
  m_lam = np.argmin(m)
  return m_lam

def solve_ridge_svd(U, S, Vt, d, lam):
  k = len(S)
  U_k = U[:, :k]
  Vt_k = Vt[:k, :]

  filter_coef = S / (S**2 + lam)
  m = U.T @ d * filter_coef
  ut_d = U_k.T @ d
  m_lam = Vt_k.T @ (ut_d * filter_coef)
  return m_lam

# === Part E ===

def grad_descent(G, d, m_init, lam, learn_rate, max_iter):
  m = m_init
  loss = []
  for i in range(max_iter):
    grad = G.T @ (G @ m - d) + lam * m
    if not np.all(np.isfinite(grad)):
      print(f"Diverged at iteration {i} (learn_rate={learn_rate})")
      break
    L = (G @ m - d).T @ (G @ m - d)
    #print(L)
    loss.append(L)
    m = m - learn_rate * grad
  return m, loss

def plot_loss(loss):
  plt.figure(figsize=(8, 4.5))
  plt.plot(range(len(loss)), loss)
  plt.xlabel('Iteration')
  plt.ylabel('Loss')
  plt.title('Loss vs. Iteration')
  plt.grid(True, alpha=0.3)
  plt.tight_layout()
  plt.show()
  plt.close()


# === MAIN ===

def main():
  df = load_data('mystery_system.csv')
  plot_data(df)
  print()

  t = df['t_days'].to_numpy()
  v = df['v_ms']
  v_centered = (v - np.mean(v)).to_numpy()
  sigma = df['sigma_ms']
  max_period = df['t_days'].max()
  N = len(df)
  d = v_centered
  T = max_period
  min_period = 4

  freqs = collect_freqs(t, min_period, max_period)
  G = build_G_matrix(t, freqs)

  amplitudes, max_amplitude = compute_amplitudes(G, d)
  #print(amplitudes)
  #print(max_amplitude)
  amplitude_spectrum(freqs, amplitudes, max_amplitude)
  print()

  U, S, Vt, cond_num, sigma_max, sigma_min = calculate_cond_num(G)
  print(f"Condition number: {cond_num}")

  lam = 0.0000001 # temporary -- need to make a function to find a better lambda

  m_lam = solve_ridge(G, d) # this is definitely not what i thought
  #print(f"Minimum value of m: {m_lam}")
  m_lam_svd = solve_ridge_svd(U, S, Vt, d, lam) # this is more like it
  #print(f"Minimum value of m using SVD: {m_lam_svd}")
  print()

  learn_rate = 0.5 * (2 / (sigma_max**2 + lam)) # halved the max possible value
  print(f"Learning rate: {learn_rate}")
  m_init = np.zeros(G.shape[1])
  m_grad_des, loss = grad_descent(G, d, m_init, lam, learn_rate, max_iter=1000)
  #print(f"Minimum value of m using gradient descent: {m_grad_des}")
  plot_loss(loss)

if __name__ == '__main__':
  main()
