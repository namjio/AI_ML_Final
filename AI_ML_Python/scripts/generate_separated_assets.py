import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
REPORT_DIR = os.path.join(ROOT, "data", "report_assets")
os.makedirs(REPORT_DIR, exist_ok=True)

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (27, 31),
    (29, 31), (24, 26), (26, 28), (28, 30), (28, 32), (30, 32)
]

def load_seq_from_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values
        pts_seq.append(pts)
    return np.array(pts_seq)

def post_process(raw_seq):
    if len(raw_seq) == 0:
        return raw_seq
    seq = raw_seq.copy()
    LEFT_FOOT = 31
    RIGHT_FOOT = 32
    if seq.shape[1] > max(LEFT_FOOT, RIGHT_FOOT):
        foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
        seq[:, :, 1] -= foot_y[:, None]
        seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    for i in range(seq.shape[1]):
        for c in range(3):
            seq[:, i, c] = np.convolve(seq[:, i, c], np.ones(3)/3, mode='same')
    return seq

def main():
    person_npz = os.path.join(RAW_KEYPOINT_DIR, "L을가져가_person.npz")
    char_npz = os.path.join(RAW_KEYPOINT_DIR, "L을가져가_character.npz")

    if not os.path.exists(person_npz) or not os.path.exists(char_npz):
        print("❌ Separated npz files not found. Please run extraction first.")
        return

    person_raw = load_seq_from_npz(person_npz)
    char_raw = load_seq_from_npz(char_npz)

    person_proc = post_process(person_raw)
    char_proc = post_process(char_raw)

    print(f"Person frames: {len(person_raw)}, Character frames: {len(char_raw)}")

    # 1. Jitter Timeseries Comparison (Person vs Character Right Wrist Y)
    wrist_idx = 16
    p_y = person_raw[:, wrist_idx, 1] if person_raw.shape[1] > wrist_idx else np.zeros(len(person_raw))
    c_y = char_raw[:, wrist_idx, 1] if char_raw.shape[1] > wrist_idx else np.zeros(len(char_raw))

    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(len(p_y)), p_y, color='blue', alpha=0.7, label='Person Right Wrist Y')
    plt.plot(np.arange(len(c_y)), c_y, color='orange', alpha=0.7, label='Character Right Wrist Y')
    plt.title("Problem Identification: Person vs Character Right Wrist Jitter Comparison")
    plt.xlabel("Frame Index")
    plt.ylabel("Y Position (Height)")
    plt.legend()
    plt.grid(True)
    jitter_path = os.path.join(REPORT_DIR, "joint_jitter_timeseries.png")
    plt.savefig(jitter_path, dpi=300)
    plt.close()
    print(f"📌 Saved separated jitter timeseries -> {jitter_path}")

    # 2. Before vs After Trajectory for Person
    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(len(p_y)), p_y, color='red', linestyle='--', label='Person Raw (Before)')
    p_proc_y = person_proc[:, wrist_idx, 1] if person_proc.shape[1] > wrist_idx else p_y
    plt.plot(np.arange(len(p_proc_y)), p_proc_y, color='blue', linestyle='-', linewidth=2, label='Person Post-Processed (After)')
    plt.title("Results & Evaluation: Person Motion Before vs After Post-Processing")
    plt.xlabel("Frame Index")
    plt.ylabel("Y Position (Height)")
    plt.legend()
    plt.grid(True)
    traj_path = os.path.join(REPORT_DIR, "before_after_trajectory.png")
    plt.savefig(traj_path, dpi=300)
    plt.close()
    print(f"📌 Saved person trajectory comparison -> {traj_path}")

    # 3. 3D Motion Comparison GIF: Person (Left) vs Character (Right)
    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    min_frames = min(len(person_proc), len(char_proc))
    step = max(1, min_frames // 30)
    frame_indices = list(range(0, min_frames, step))[:30]

    def update(idx):
        f = frame_indices[idx]
        ax1.clear()
        ax2.clear()
        
        ax1.view_init(elev=15, azim=-75)
        ax2.view_init(elev=15, azim=-75)

        # Person
        p_pts = person_proc[f]
        ax1.scatter(p_pts[:, 0], p_pts[:, 2], p_pts[:, 1], c='blue', s=15)
        for p1, p2 in POSE_CONNECTIONS:
            ax1.plot([p_pts[p1, 0], p_pts[p2, 0]], [p_pts[p1, 2], p_pts[p2, 2]], [p_pts[p1, 1], p_pts[p2, 1]], color='blue', alpha=0.8)
        ax1.set_title(f"Human Person Motion\nFrame: {f}")
        ax1.set_xlim([-1, 1])
        ax1.set_ylim([-1, 1])
        ax1.set_zlim([0, 2])

        # Character
        c_pts = char_proc[f]
        ax2.scatter(c_pts[:, 0], c_pts[:, 2], c_pts[:, 1], c='orange', s=15)
        for p1, p2 in POSE_CONNECTIONS:
            ax2.plot([p_pts[p1, 0], p_pts[p2, 0]], [p_pts[p1, 2], p_pts[p2, 2]], [p_pts[p1, 1], p_pts[p2, 1]], color='orange', alpha=0.8)
        ax2.set_title(f"3D Character Motion\nFrame: {f}")
        ax2.set_xlim([-1, 1])
        ax2.set_ylim([-1, 1])
        ax2.set_zlim([0, 2])

    ani = animation.FuncAnimation(fig, update, frames=len(frame_indices), interval=150)
    gif_path = os.path.join(REPORT_DIR, "before_after_comparison.gif")
    ani.save(gif_path, writer='pillow', fps=8)
    plt.close()
    print(f"📌 Saved Person vs Character motion comparison GIF -> {gif_path}")

if __name__ == "__main__":
    main()
