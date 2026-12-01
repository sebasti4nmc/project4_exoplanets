from exo import get_data, construct_g
import matplotlib.pyplot as plt
import numpy as np

def main():
    d, times, frequencies = get_data('mystery_system.csv')
    G = construct_g(frequencies, times)
    print(G)
    ...

if __name__ == "__main__":
    main()