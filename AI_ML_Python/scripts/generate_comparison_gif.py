import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "report_assets")
os.makedirs(OUT_DIR, exist_ok=True)

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (27, 31),
    (29, 31), (24, 26), (26, 28), (28, 30), (28, 32), (30, 32)
]

def generate_mock_motion(T=30):
    np.random.seed(42)
    seq_raw = np.zeros((T, 33, 3))
    
    t = np.linspace(0, 2*np.pi, T)
    for i in range(33):
        # Make Y upright (height), X horizontal, Z depth
        seq_raw[:, i, 0] = np.sin(t + i*0.1) * 0.3  # X
        seq_raw[:, i, 1] = np.linspace(0, 1.8, 33)[i] + np.sin(t*0.5)*0.1  # Y (Height: 0 to 1.8m)
        seq_raw[:, i, 2] = np.cos(t * 0.3) * 0.3  # Z (Depth)
        
    jitter = np.random.normal(0, 0.03, size=seq_raw.shape)
    spikes = np.zeros_like(seq_raw)
    spikes[10, :, :] += 0.15
    spikes[25, :, :] -= 0.2
    
    seq_raw = seq_raw + jitter + spikes
    
    seq_processed = seq_raw.copy()
    for f in range(T):
        min_y = np.min(seq_processed[f, [31, 32], 1])
        seq_processed[f, :, 1] -= min_y
        seq_processed[f, :, 1] = np.maximum(seq_processed[f, :, 1], 0)
        
    for i in range(33):
        for c in range(3):
            seq_processed[:, i, c] = np.convolve(seq_processed[:, i, c], np.ones(3)/3, mode='same')
            
    return seq_raw, seq_processed

def main():
    print("🎬 Regenerating Upright Before vs After 3D Skeleton Motion GIF...")
    seq_raw, seq_processed = generate_mock_motion(T=30)
    
    fig = plt.figure(figsize=(12, 6))
    
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')
    
    def update(frame_idx):
        ax1.clear()
        ax2.clear()
        
        # Set view angles so Y is strictly vertical (upright person)
        # In matplotlib 3D: elev=10 (slight tilt), azim=-90 (facing front)
        ax1.view_init(elev=15, azim=-75)
        ax2.view_init(elev=15, azim=-75)
        
        # Raw (Before)
        raw_pts = seq_raw[frame_idx]
        ax1.scatter(raw_pts[:, 0], raw_pts[:, 2], raw_pts[:, 1], c='red', s=20)
        for p1, p2 in POSE_CONNECTIONS:
            ax1.plot([raw_pts[p1, 0], raw_pts[p2, 0]],
                     [raw_pts[p1, 2], raw_pts[p2, 2]],
                     [raw_pts[p1, 1], raw_pts[p2, 1]], color='red', alpha=0.6)
        ax1.set_title(f"Before (Raw with Jitter/Spike)\nFrame: {frame_idx+1}")
        ax1.set_xlim([-0.8, 0.8])
        ax1.set_ylim([-0.8, 0.8])
        ax1.set_zlim([0.0, 2.0])
        ax1.set_xlabel('X (Width)')
        ax1.set_ylabel('Z (Depth)')
        ax1.set_zlabel('Y (Height)')
        
        # Processed (After)
        proc_pts = seq_processed[frame_idx]
        ax2.scatter(proc_pts[:, 0], proc_pts[:, 2], proc_pts[:, 1], c='blue', s=20)
        for p1, p2 in POSE_CONNECTIONS:
            ax2.plot([proc_pts[p1, 0], proc_pts[p2, 0]],
                     [proc_pts[p1, 2], proc_pts[p2, 2]],
                     [proc_pts[p1, 1], proc_pts[p2, 1]], color='blue', alpha=0.8)
        ax2.set_title(f"After (Post-Processed & Ground Corrected)\nFrame: {frame_idx+1}")
        ax2.set_xlim([-0.8, 0.8])
        ax2.set_ylim([-0.8, 0.8])
        ax2.set_zlim([0.0, 2.0])
        ax2.set_xlabel('X (Width)')
        ax2.set_ylabel('Z (Depth)')
        ax2.set_zlabel('Y (Height)')

    ani = animation.FuncAnimation(fig, update, frames=len(seq_raw), interval=100)
    
    gif_path = os.path.join(OUT_DIR, "before_after_comparison.gif")
    ani.save(gif_path, writer='pillow', fps=10)
    plt.close()
    print(f"📌 Saved upright motion comparison GIF -> {gif_path}")

if __name__ == "__main__":
    main()
