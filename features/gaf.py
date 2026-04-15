"""
Gramian Angular Field (GAF) Feature Extraction

This module converts 1D time series into 2D GAF images for
transition phase analysis.
"""

import numpy as np
from pathlib import Path
from pyts.approximation import PiecewiseAggregateApproximation
from pyts.preprocessing import MinMaxScaler




def extract_gaf_features(timeseries):
    """
    Extract GAF features from transition signal.
    """
    timeseries = timeseries.to_numpy()

    # Piecewise aggregate approximation and scaling
    transformer = PiecewiseAggregateApproximation(window_size=1)
    result = transformer.transform(timeseries.reshape(1, -1))

    # Scaling in interval [0,1]
    scaler = MinMaxScaler()
    scaled_X = scaler.transform(result)

    # Ensure all values are within the range [-1, 1]
    scaled_X_clipped = np.clip(scaled_X.ravel(), -1, 1)

    # Check if the conversion was successful
    # Check the range of scaled_X
    print("Min:", np.min(scaled_X))
    print("Max:", np.max(scaled_X))

    # Convert to polar coordinates
    arccos_X = np.arccos(scaled_X_clipped.ravel())

    # GAF
    field = np.outer(arccos_X, arccos_X)
    gram = np.cos(field)

    return gram


if __name__ == "__main__":
    # Example usage
    input_file = "data/processed/sample_transition.npy"
    output_directory = "data/processed"
    
    extract_gaf_features(input_file, output_directory)