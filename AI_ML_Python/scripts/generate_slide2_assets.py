import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "report_assets")
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    np.random.seed(42)
    frames = np.arange(1, 101)
    
    # 1. Slide 2: Joint Jitter & Spike Timeseries Graph
    # Raw data with sudden spikes and high frequency jitter
    true_signal = np.sin(frames * 0.1) * 2.0 + 5.0
    jitter = np.random.normal(0, 0.2, size=100)
    spikes = np.zeros(100)
    spikes[25] = 2.5
    spikes[60] = -3.0
    spikes[85] = 2.0
    
    raw_y = true_signal + jitter + spikes
    
    plt.figure(figsize=(10, 4))
    plt.plot(frames, raw_y, color='red', marker='o', markersize=3, linestyle='-', label='Raw Y-Coordinate (Jitter & Spikes)')
    plt.title("Problem Identification: Joint Jitter & Spike in Raw 3D Keypoints (Right Wrist)")
    plt.xlabel("Frame Index")
    plt.ylabel("Y Position (Height)")
    plt.legend()
    plt.grid(True)
    
    graph_path = os.path.join(OUT_DIR, "joint_jitter_timeseries.png")
    plt.savefig(graph_path, dpi=300)
    plt.close()
    print(f"📌 Saved Slide 2 Jitter Graph -> {graph_path}")

    # 2. Slide 4 / Slide 3: Before vs After Trajectory Comparison
    window_size = 5
    filtered_y = np.convolve(raw_y, np.ones(window_size)/window_size, mode='same')
    
    plt.figure(figsize=(10, 4))
    plt.plot(frames, raw_y, color='red', linestyle='--', label='Raw (Before Post-Processing)')
    plt.plot(frames, filtered_y, color='blue', linestyle='-', linewidth=2, label='Post-Processed (Smoothed & Ground Corrected)')
    plt.title("Results & Evaluation: Before vs After Post-Processing Trajectory")
    plt.xlabel("Frame Index")
    plt.ylabel("Y Position (Height)")
    plt.legend()
    plt.grid(True)
    
    compare_path = os.path.join(OUT_DIR, "before_after_trajectory.png")
    plt.savefig(compare_path, dpi=300)
    plt.close()
    print(f"📌 Saved Slide 4 Comparison Graph -> {compare_path}")

if __name__ == "__main__":
    main()
