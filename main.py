"""
Main Entry Point for PLC Fake Detection Pipeline

This script orchestrates the entire data processing workflow:
1. Signal Segmentation (Transition vs. Steady-State)
2. Feature Extraction (GAF, Histogram, WPT)
3. Result Visualization and Saving
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob

# Add project root to path to allow imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocess.segmentation import segment_signal
from features.gaf import extract_gaf_features
from features.histogram import extract_histogram_features
from features.wavelet_packet import extract_wpt_features


def plot_results(data, transition_signal, steady_signal, output_path):
    """
    Visualize the segmented signals.
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    axes[0].plot(data['C1 in V'], label='Original Signal')
    axes[0].set_title(f'Original Signal - {output_path}')
    axes[0].set_xlabel('Sample Index')
    axes[0].set_ylabel('Voltage (V)')

    if transition_signal is not None:
        axes[1].plot(transition_signal, label='Signal Segment')
        axes[1].set_title('Signal Transition Segment')
        axes[1].set_xlabel('Sample Index')
        axes[1].set_ylabel('Voltage (V)')

    if steady_signal is not None:
        axes[2].plot(steady_signal, label='Steady State Segment')
        axes[2].set_title('High-level Steady State Segment')
        axes[2].set_xlabel('Sample Index')
        axes[2].set_ylabel('Voltage (V)')

    plt.tight_layout()
    plt.show()
    plt.close()


def main():
    # --- Configuration ---
    # Update this path to your actual raw data file
    base_path = "data/raw/" 
    output_dir = "data/processed"
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"--- Starting Pipeline for: {base_path} ---")


    total_time_us = 400
    start_time_before_us = 100

    delay_time_ms = 1
    steady_state_time_ms = 5
    window_size = 20  # Window size for determining rising edge

    # Parameter settings
    original_sampling_rate = 1.67e6  # Original sampling rate: 1.67MHz
    new_sampling_rate = 1e6  # Target sampling rate: 1MHz
    threshold = 1.2  # Set threshold to 1.2V for identifying rising edge start
    window_size = 10  # Window size for checking rising edge, in number of samples

    # Iterate through files and process
    csv_files = [f for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))
                 for f in glob.glob(os.path.join(base_path, d, '*.CSV'))]
    for file_path in csv_files:
        # Step 1: Signal Segmentation. Preprocess to obtain transition stage and stable stage signals
        print("\n[Step 1/4] Segmenting signal...")
        raw_data, transition_signal_segment, steady_state_segment = segment_signal(file_path, total_time_us,
                                                                                   start_time_before_us, delay_time_ms,
                                                                                   steady_state_time_ms, window_size,
                                                                                   new_sampling_rate, original_sampling_rate, threshold)
        
        # Visualize results
        plot_results(raw_data, transition_signal_segment, steady_state_segment, os.path.basename(file_path))
        
        # Step 2: GAF Feature Extraction (Transition Phase)
        print("\n[Step 2/4] Extracting GAF features (Transition)...")
        features_gaf_matrix  = extract_gaf_features(transition_signal_segment)
        print(features_gaf_matrix.shape)
        plt.imshow(features_gaf_matrix, cmap='tab20c_r', interpolation='nearest')
        plt.title('Gramian Angular Field')
        plt.colorbar()
        plt.show()
        plt.close
        
        # Step 3: Histogram & Statistical Features (Steady-State)
        print("\n[Step 3/4] Extracting Histogram features (Steady-State)...")
        features_time  = extract_histogram_features(steady_state_segment)
        
        # Step 4: Wavelet Packet Transform (Steady-State)
        print("\n[Step 4/4] Extracting WPT Energy features (Steady-State)...")
        features_freq  = extract_wpt_features(steady_state_segment)
        
        # --- Final Summary ---
        print("\n" + "="*40)
        print("Pipeline Completed Successfully!")
            


if __name__ == "__main__":
    main()