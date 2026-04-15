"""
Wavelet Packet Transform (WPT) Energy Feature Extraction

This module computes wavelet packet decomposition and extracts
energy features from steady-state signals.
"""

import numpy as np
import pywt
from pathlib import Path




def extract_wpt_features(signal, wavelet='db5', maxlevel=5):
    """
    Extract wavelet packet energy features from steady-state signal.
    """
    
    wp = pywt.WaveletPacket(data=signal, wavelet=wavelet, mode='symmetric', maxlevel=maxlevel)

    # Extract coefficients of all nodes at level maxlevel
    nodes = [node.path for node in wp.get_level(maxlevel, 'natural')]
    coefficients = {node: wp[node].data for node in nodes}

    # Normalize coefficients
    max_coeff = max(np.max(np.abs(coeffs))
                    for coeffs in coefficients.values())
    if max_coeff > 0:
        normalized_coeffs = [coeffs / max_coeff for coeffs in coefficients.values()]
    else:
        normalized_coeffs = list(coefficients.values())

    # Calculate energy of coefficients for each node
    energies = [np.sum(coeffs ** 2) for coeffs in normalized_coeffs]

    energies_np = np.array(energies)
    return energies_np


if __name__ == "__main__":
    # Example usage
    input_file = "data/processed/sample_steady.npy"
    output_directory = "data/processed"
    
    extract_wpt_features(input_file, output_directory, wavelet='db4', level=4)