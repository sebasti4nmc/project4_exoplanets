import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PI = np.pi

def get_data(file):
    data = pd.read_csv(file)
    data.columns = data.columns.str.strip().str.lstrip('#').str.strip()

    # Make dataframe
    dataframe = pd.DataFrame(data)
    T_max = dataframe['t_days'].max()
    N = len(dataframe)
    v_centered = dataframe['v_ms'] - dataframe['v_ms'].mean()

    # Velocity and time data
    d = (v_centered).to_numpy()
    t = (dataframe['t_days']).to_numpy()

    # Set frequencies
    df = 1.0 / (4.0 * T_max)
    f_min = 1.0 / (2.0 * T_max)
    f_max = 1.0 / 4.0
    f = np.arange(f_min, f_max + df, df)

    return d, t, f


def construct_g(f, t):
    n, m = len(t), len(f)
    G = np.zeros((n, 2*m))

    for i in range(n):
        for j in range(m):
                G[i, 2*j] = np.cos(2 * PI * f[j]* t[i])
                G[i, 2*j +1] = np.sin(2 * PI * f[j] * t[i])

    return G


def main():
    d, times, frequencies = get_data('mystery_system.csv')
    G = construct_g(frequencies, times)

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
    
    # using SVD to collect singular values
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    sigma = np.diag(S)
    sigma_max = np.max(sigma)
    sigma_min = np.min(sigma[sigma != 0]) # nonzero value
    cond_num = sigma_max / sigma_min # condition number
    print(f"Condition number: {cond_num}")

if __name__ == "__main__":
    main()
