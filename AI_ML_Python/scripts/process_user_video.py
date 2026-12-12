import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mediapipe as mp
import matplotlib.animation as animation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_PATH = os.path.join(ROOT, "data", "raw_videos", "L을가져가_1.mp4")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
REPORT_DIR = os.path.join(ROOT, "data", "report_assets")

os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

def extract_and_process():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ Video not found at {VIDEO_PATH}")
        return False

    print(f"🎬 Processing video: {VIDEO_PATH}")
    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    pose_rows = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,  # flip for Unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1

    cap.release()
    pose_model.close()

    if not pose_rows:
        print("❌ No pose landmarks detected in the video.")
        return False

    df = pd.DataFrame(pose_rows)
    npz_path = os.path.join(RAW_KEYPOINT_DIR, "L을가져가_1.npz")
    np.savez(npz_path, data=df.to_numpy())
    print(f"📌 Saved raw keypoints -> {npz_path}")

    # Process sequence (T, 33, 3)
    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values
        pts_seq.append(pts)
    raw_seq = np.array(pts_seq)

    # Post-processing: Height correction (Ground level = 0)
    LEFT_FOOT = 31
    RIGHT_FOOT = 32
    processed_seq = raw_seq.copy()
    
    if processed_seq.shape[0] > 0 and processed_seq.shape[1] > max(LEFT_FOOT, RIGHT_FOOT):
        foot_y = np.minimum(processed_seq[:, LEFT_FOOT, 1], processed_seq[:, RIGHT_FOOT, 1])
        processed_seq[:, :, 1] -= foot_y[:, None]
        processed_seq[:, :, 1] = np.maximum(processed_seq[:, :, 1], 0)
        
        # Temporal smoothing
        for i in range(processed_seq.shape[1]):
            for c in range(3):
                processed_seq[:, i, c] = np.convolve(processed_seq[:, i, c], np.ones(3)/3, mode='same')

    # Generate Report Assets
    generate_assets(raw_seq, processed_seq)
    return True

def generate_assets(raw_seq, processed_seq):
    print("📊 Generating report assets from actual video data...")
    T = raw_seq.shape[0]
    if T < 5:
        T = max(T, 10)

    # 1. Jitter Timeseries (Right Wrist landmark 16 y-coordinate)
    wrist_idx = 16
    raw_y = raw_seq[:, wrist_idx, 1] if raw_seq.shape[1] > wrist_idx else np.zeros(T)
    frames = np.arange(len(raw_y))

    plt.figure(figsize=(10, 4))
    plt.plot(frames, raw_y, color='red', marker='o', markersize=3, linestyle='-', label='Raw Right Wrist Y-Coordinate')
    plt.title("Problem Identification: Raw Joint Jitter & Spike (L을가져가_1)")
    plt.xlabel("Frame Index")
    plt.ylabel("Y Position (Height)")
    plt.legend()
    plt.grid(True)
    jitter_path = os.path.join(REPORT_DIR, "joint_jitter_timeseries.png")
    plt.savefig(jitter_path, dpi=300)
    plt.close()
    print(f"📌 Saved jitter timeseries -> {jitter_path}")

    # 2. Before vs After Trajectory Comparison
    proc_y = processed_seq[:, wrist_idx, 1] if processed_seq.shape[1] > wrist_idx else np.zeros(T)
    plt.figure(figsize=(10, 4))
    plt.plot(frames, raw_y, color='red', linestyle='--', label='Raw (Before Post-Processing)')
    plt.plot(frames, proc_y, color='blue', linestyle='-', linewidth=2, label='Post-Processed (Smoothed & Ground Corrected)')
    plt.title("Results & Evaluation: Before vs After Trajectory Comparison")
    plt.xlabel("Frame Index")
    plt.ylabel("Y Position (Height)")
    plt.legend()
    plt.grid(True)
    compare_path = os.path.join(REPORT_DIR, "before_after_trajectory.png")
    plt.savefig(compare_path, dpi=300)
    plt.close()
    print(f"📌 Saved trajectory comparison -> {compare_path}")

    # 3. 3D Skeleton Comparison GIF
    POSE_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
        (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
        (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (27, 31),
        (29, 31), (24, 26), (26, 28), (28, 30), (28, 32), (30, 32)
    ]

    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    # Subsample frames if too long (max 40 frames for GIF)
    step = max(1, T // 30)
    frame_indices = list(range(0, T, step))[:30]

    def update(idx):
        f = frame_indices[idx]
        ax1.clear()
        ax2.clear()
        
        ax1.view_init(elev=15, azim=-75)
        ax2.view_init(elev=15, azim=-75)

        # Raw
        r_pts = raw_seq[f]
        ax1.scatter(r_pts[:, 0], r_pts[:, 2], r_pts[:, 1], c='red', s=15)
        for p1, p2 in POSE_CONNECTIONS:
            ax1.plot([r_pts[p1, 0], r_pts[p2, 0]], [r_pts[p1, 2], r_pts[p2, 2]], [r_pts[p1, 1], r_pts[p2, 1]], color='red', alpha=0.6)
        ax1.set_title(f"Before (Raw)\nFrame: {f}")
        ax1.set_xlim([-1, 1])
        ax1.set_ylim([-1, 1])
        ax1.set_zlim([-1, 2])

        # Processed
        p_pts = processed_seq[f]
        ax2.scatter(p_pts[:, 0], p_pts[:, 2], p_pts[:, 1], c='blue', s=15)
        for p1, p2 in POSE_CONNECTIONS:
            ax2.plot([p_pts[p1, 0], p_pts[p2, 0]], [p_pts[p1, 2], p_pts[p2, 2]], [p_pts[p1, 1], p_pts[p2, 1]], color='blue', alpha=0.8)
        ax2.set_title(f"After (Post-Processed)\nFrame: {f}")
        ax2.set_xlim([-1, 1])
        ax2.set_ylim([-1, 1])
        ax2.set_zlim([-1, 2])

    ani = animation.FuncAnimation(fig, update, frames=len(frame_indices), interval=150)
    gif_path = os.path.join(REPORT_DIR, "before_after_comparison.gif")
    ani.save(gif_path, writer='pillow', fps=8)
    plt.close()
    print(f"📌 Saved motion comparison GIF -> {gif_path}")

if __name__ == "__main__":
    extract_and_process()
