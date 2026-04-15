"""
Signal Segmentation Module

This module implements Algorithm 1 for detecting signal transitions
and segmenting raw signals into transition and steady-state phases.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal as scipy_signal


def is_rising_edge(signal_segment, index, continuous_rising=20):
    """Check whether consecutive 'continuous_rising' points starting from index are all rising"""
    if index + continuous_rising > len(signal_segment):
        return False  # Ensure there are enough points starting from index

    # Iterate over these points, ensuring each point is higher than the previous
    for i in range(index, index + continuous_rising - 1):
        if signal_segment[i + 1] <= signal_segment[i]:
            return False
    return True


# Function to check if a point is stable
def is_stable_point(signal_segment, stable_window_size=50, stable_threshold=0.5):
    if len(signal_segment) < stable_window_size:
        return False
    window_variance = signal_segment.rolling(window=stable_window_size).var().dropna()
    return (window_variance < stable_threshold).all()

def find_signal_transition(resampled_data, threshold, total_time_us, start_time_before_us, new_sampling_rate):
    samples_needed = int(total_time_us * 1e-6 * new_sampling_rate)
    start_samples_before = int(start_time_before_us * 1e-6 * new_sampling_rate)

    for index, value in resampled_data['C1 in V'].items():
        if value >= threshold:
            start_index = max(0, index - start_samples_before)
            end_index = min(len(resampled_data), start_index + samples_needed + 1)

            if end_index > len(resampled_data):
                continue

            signal_segment = resampled_data['C1 in V'][start_index:end_index]

            # Starting from the threshold point, check for consecutive rising points
            if is_rising_edge(signal_segment, index - start_index):
                # Check stability at the start and end points
                if is_stable_point(signal_segment[:50], 50) and is_stable_point(signal_segment[-50:], 50):
                    return signal_segment, end_index  # Return signal segment and its end index

    return None, None

# Function to find high-level steady state
def find_steady_state(resampled_data, start_index, delay_time_ms, steady_state_time_ms, new_sampling_rate):
    delay_samples = int(delay_time_ms * 1e-3 * new_sampling_rate)  # Delay samples
    steady_state_samples = int(steady_state_time_ms * 1e-3 * new_sampling_rate)  # Steady state samples
    start_index += delay_samples  # Add delay
    end_index = start_index + steady_state_samples
    if end_index <= len(resampled_data):
        return resampled_data['C1 in V'][start_index:end_index].reset_index(drop=True)
    return None


def resample_data(data, original_rate, new_rate):
    sample_factor = int(original_rate / new_rate)  
    return data.iloc[::sample_factor].reset_index(drop=True)

def segment_signal(file_path, total_time_us, start_time_before_us, delay_time_ms, steady_state_time_ms, window_size, new_sampling_rate, original_sampling_rate, threshold):
    """
    Main function to segment raw signal into transition and steady-state phases.
    """
    raw_data = pd.read_csv(file_path, usecols=['C1 in V'])  # Pandas DataFrame
    resampled_data = resample_data(raw_data, original_sampling_rate, new_sampling_rate)
    # Use resampled data (1M) for transition
    transition_signal_segment, signal_end_index = find_signal_transition(resampled_data, threshold, total_time_us,
                                                                         start_time_before_us, 
                                                                         new_sampling_rate)
    # Use original sampling rate (1.67M) for steady state, as some frequencies are between 0.5-0.8M
    # These can only be displayed at the original sampling rate
    steady_state_segment = None
    if signal_end_index is not None:
        # Should use raw_data and original_sampling_rate, not resampled_data
        steady_state_segment = find_steady_state(raw_data, signal_end_index, delay_time_ms, steady_state_time_ms,
                                                 original_sampling_rate)
    return raw_data, transition_signal_segment, steady_state_segment


if __name__ == "__main__":
    # Example usage
    input_file = "data/raw/sample_signal.csv"
    output_directory = "data/processed"
    
    aw_data, transition_signal_segment, steady_state_segment = segment_signal(input_file, output_directory)