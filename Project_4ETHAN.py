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

# === Part F ===

def lasso_lambda_max(G, d):
  # smallest lambda for which the lasso solution is exactly zero
  g = G.T @ d
  return np.max(np.hypot(g[0::2], g[1::2]))

def soft_threshold_groups(z, thresh):
  # shrink each (a_j, b_j) pair toward zero by `thresh` in length
  pairs = z.reshape(-1, 2)
  norms = np.hypot(pairs[:, 0], pairs[:, 1])
  scale = np.zeros_like(norms)
  nonzero = norms > 0
  scale[nonzero] = np.maximum(0.0, 1.0 - thresh / norms[nonzero])
  return (pairs * scale[:, None]).reshape(-1)

def solve_lasso(G, d, lam, sigma_max, m_init=None, max_iter=5000, tol=1e-8):
  eta = 1.0 / sigma_max**2          # sigma_max is the largest singular value of G
  m = np.zeros(G.shape[1]) if m_init is None else m_init.copy()
  loss = []
  for i in range(max_iter):
    resid = G @ m - d
    amps = np.hypot(m[0::2], m[1::2])
    loss.append(0.5 * resid @ resid + lam * np.sum(amps))   # Eq. (8)

    z = m - eta * (G.T @ resid)                              # gradient step
    m_new = soft_threshold_groups(z, eta * lam)              # shrink, Eq. (9)

    if np.linalg.norm(m_new - m) <= tol * max(1.0, np.linalg.norm(m)):
      m = m_new
      break
    m = m_new
  return m, loss

def amplitudes_from_m(m):
  return np.hypot(m[0::2], m[1::2])

## Sweep and validate different lambda values

def validate_lasso(G, d, fracs, n_splits=10, test_frac=0.2, seed=0,
                   max_iter=5000, tol=1e-8):
  rng = np.random.default_rng(seed)
  N = len(d)
  n_test = int(round(test_frac * N))

  lam_max = lasso_lambda_max(G, d)          # from the full data set
  lambdas = fracs * lam_max                 # same absolute grid for every split
  order = np.argsort(lambdas)[::-1]         # large -> small for warm starts

  train_err = np.zeros((n_splits, len(lambdas)))
  test_err = np.zeros((n_splits, len(lambdas)))
  n_nonzero = np.zeros((n_splits, len(lambdas)))

  for s in range(n_splits):
    idx = rng.permutation(N)
    te, tr = idx[:n_test], idx[n_test:]
    Gtr, dtr = G[tr], d[tr]
    Gte, dte = G[te], d[te]

    sigma_max_tr = np.linalg.norm(Gtr, 2)   # largest singular value of the training matrix
    m = np.zeros(G.shape[1])                # warm start, carried from larger lambda

    for k in order:
      m, _ = solve_lasso(Gtr, dtr, lambdas[k], sigma_max_tr,
                         m_init=m, max_iter=max_iter, tol=tol)
      train_err[s, k] = np.sqrt(np.mean((Gtr @ m - dtr)**2))
      test_err[s, k] = np.sqrt(np.mean((Gte @ m - dte)**2))
      n_nonzero[s, k] = np.count_nonzero(amplitudes_from_m(m))

  return (lambdas, lam_max,
          train_err.mean(0), test_err.mean(0), test_err.std(0),
          n_nonzero.mean(0))

def plot_validation(lambdas, train_mean, test_mean, test_std, sigma=None,
                    ridge_best=None, title='Lasso validation'):
  best = np.argmin(test_mean)
  plt.figure(figsize=(8, 4.5))
  plt.plot(lambdas, train_mean, 'o-', label='training rms')
  plt.errorbar(lambdas, test_mean, yerr=test_std, fmt='s-', capsize=3,
               label='held-out rms')
  plt.axvline(lambdas[best], color='r', linestyle='--',
              label=f'best $\\lambda$ = {lambdas[best]:.3g}')
  if sigma is not None:
    plt.axhline(sigma, color='gray', linestyle=':', label=f'$\\sigma$ = {sigma}')
  if ridge_best is not None:
    plt.axhline(ridge_best, color='green', linestyle='-.',
                label=f'best ridge held-out = {ridge_best:.2f}')
  plt.xscale('log')
  plt.xlabel(r'$\lambda$')
  plt.ylabel('rms error [m/s]')
  plt.title(title)
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()
  plt.close()
  return best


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
  m_grad_des, loss_ridge = grad_descent(G, d, m_init, lam, learn_rate, max_iter=1000)
  #print(f"Minimum value of m using gradient descent: {m_grad_des}")
  plot_loss(loss_ridge)
  amps_ridge = amplitudes_from_m(m_grad_des)
  amplitude_spectrum(freqs, amps_ridge, amps_ridge.max())

  # SWEEP LAMBDA VALUES
  fracs = np.logspace(np.log10(0.05), np.log10(0.6), 15)
  lambdas, lam_max, tr_err, te_err, te_std, nnz = validate_lasso(G, d, fracs, n_splits=10)
  best = plot_validation(lambdas, tr_err, te_err, te_std, sigma=2.5)
  lam_lasso = lambdas[best]
  print(f"Best lasso lambda = {lam_lasso:.4g} ({lam_lasso/lam_max:.2f} lam_max)")
  print(f"Best held-out rms = {te_err[best]:.3f} m/s")

  lam_max = lasso_lambda_max(G, d)          # from the full data set
  lam_lasso = 0.25 * lam_max  # Choose lambda roughly in the middle of our range
  m_lassos, loss_lasso = solve_lasso(G, d, lam_lasso, sigma_max)
  amps_lasso = amplitudes_from_m(m_lassos)
  plot_loss(loss_lasso)
  print("nonzero frequencies:", np.count_nonzero(amps_lasso))

  # Finding masses of planets from amplitudes
  # Get 3 periods from lasso peaks
  idx = np.nonzero(amps_lasso)[0]
  groups = np.split(idx, np.where(np.diff(idx) >= 4)[0] + 1)
  peaks = [g[np.argmax(amps_lasso[g])] for g in groups]
  peaks = sorted(peaks, key=lambda j: amps_lasso[j], reverse=True)[:3]
  P = 1 / freqs[peaks]

  # Refit of periods with no penalty to find true K
  X = np.ones((len(t), 7))
  X[:, 1::2] = np.cos(2 * np.pi * t[:, None] / P)
  X[:, 2::2] = np.sin(2 * np.pi * t[:, None] / P)
  coef = np.linalg.lstsq(X, d, rcond=None)[0]
  cov = 2.5**2 * np.linalg.inv(X.T @ X)
  a, b = coef[1::2], coef[2::2]
  K = np.hypot(a, b)
  K_err = np.sqrt(np.diag(cov)[1::2] * a**2 + np.diag(cov)[2::2] * b**2) / K
  print(f"Periods: {P}")

  # Finding Masses
  m_sini = K / (0.0895 * (P / 365.25)**(-1/3))
  m_sini_err = m_sini * K_err / K

  for i in range(3):
    print(f"P = {P[i]:.2f} d   K = {K[i]:.2f} ± {K_err[i]:.2f} m/s   m sin i "
          f"= {m_sini[i]:.1f} ± {m_sini_err[i]:.1f} M_Earth   "
          f"(lasso peak {amps_lasso[peaks[i]]:.2f} m/s)")

if __name__ == '__main__':
  main()