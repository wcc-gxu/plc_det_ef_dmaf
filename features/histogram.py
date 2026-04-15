"""
Probability Histogram Feature Extraction

This module computes probability distribution histograms for
steady-state signal analysis.
"""

import numpy as np
from pathlib import Path
import scipy

def compute_histogram_features(data, bins=256, normalize=True):
    """
    Compute probability histogram features.
    
    Parameters
    ----------
    data : np.ndarray
        1D signal data
    bins : int
        Number of histogram bins
    normalize : bool
        Whether to normalize to probability distribution
    
    Returns
    -------
    tuple
        (histogram_values, bin_edges)
    """
    # Compute histogram
    hist_values, bin_edges = np.histogram(data, bins=bins, density=normalize)
    
    return hist_values, bin_edges


def compute_statistical_features(data):
    """
    Compute statistical features from signal.
    
    Parameters
    ----------
    data : np.ndarray
        1D signal data
    
    Returns
    -------
    dict
        Dictionary of statistical features
    """
    features = {
        'mean': np.mean(data),
        'std': np.std(data),
        'variance': np.var(data),
        'skewness': _compute_skewness(data),
        'kurtosis': _compute_kurtosis(data),
        'min': np.min(data),
        'max': np.max(data),
        'range': np.max(data) - np.min(data),
        'median': np.median(data),
        'q25': np.percentile(data, 25),
        'q75': np.percentile(data, 75)
    }
    
    return features


def _compute_skewness(data):
    """Compute skewness of data distribution."""
    n = len(data)
    if n < 3:
        return 0.0
    
    mean = np.mean(data)
    std = np.std(data)
    
    if std == 0:
        return 0.0
    
    return np.mean(((data - mean) / std) ** 3)


def _compute_kurtosis(data):
    """Compute kurtosis of data distribution."""
    n = len(data)
    if n < 4:
        return 0.0
    
    mean = np.mean(data)
    std = np.std(data)
    
    if std == 0:
        return 0.0
    
    return np.mean(((data - mean) / std) ** 4) - 3


def extract_histogram_features(raw_data,num_min=20, num_max=28, num_step=0.1):
    """
    Extract histogram and statistical features from steady-state signal.
    """
    # Filter out NaN values
    raw_data = raw_data[~np.isnan(raw_data)]
    # Check if the array is empty
    if raw_data.size == 0:
        raise ValueError("Processed data is empty after removing NaN values!")
    
    # Calculate histogram
    bin_edges = np.arange(num_min, num_max, num_step)
    histogram, _ = np.histogram(raw_data, bins=bin_edges)

    # Other statistical features:
    mean_value = np.mean(raw_data)  # Mean
    rms_value = np.sqrt(np.mean(raw_data ** 2))  # RMS value
    max_value = np.max(raw_data)  # Maximum value
    min_value = np.min(raw_data)  # Minimum value
    variance = np.var(raw_data)  # Variance
    std_dev = np.std(raw_data)  # Standard deviation
    peak_to_peak = np.ptp(raw_data)  # Peak-to-peak (Max - Min)

    # Dimensionless characteristic parameters:
    # Dimensionless time-domain features
    skewness = scipy.stats.skew(raw_data)  # Skewness
    kurtosis = scipy.stats.kurtosis(raw_data)  # Kurtosis
    waveform_factor = rms_value / np.mean(np.abs(raw_data))  # Waveform factor
    peak_factor = max_value / rms_value  # Peak factor
    impulse_factor = max_value / np.mean(np.abs(raw_data))  # Impulse factor
    clearance_factor = max_value / np.sqrt(np.mean(np.sqrt(np.abs(raw_data)) ** 2))  # Clearance factor

    # Combine arrays
    features = np.array([

        # Basic statistical features
        mean_value,
        mean_value,
        variance,
        std_dev,
        rms_value,
        kurtosis,
        max_value,
        min_value,
        peak_to_peak,
        # Dimensionless features
        skewness,
        kurtosis,
        waveform_factor,
        peak_factor,
        impulse_factor,
        clearance_factor

    ])

    return np.concatenate([histogram, features])


if __name__ == "__main__":
    # Example usage
    input_file = "data/processed/sample_steady.npy"
    output_directory = "data/processed"
    
    extract_histogram_features(input_file, output_directory)