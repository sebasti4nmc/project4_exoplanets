from exo import get_data, construct_g
import matplotlib.pyplot as plt
import numpy as np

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
    plt.plot(frequencies, amplitudes, marker='o', linestyle='-', markersize=4)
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
    ...

if __name__ == "__main__":
    main()