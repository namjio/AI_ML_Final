import os
import imageio
import numpy as np
import pandas as pd
import mediapipe as mp
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_PATH = os.path.join(ROOT, "data", "raw_videos", "video_1.mp4")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

def extract_region(region_name, x_start, x_end):
    print(f"🎬 Processing {region_name} (X: {x_start} ~ {x_end})...")
    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    rows = []
    reader = imageio.get_reader(VIDEO_PATH)
    for f_idx, frame in enumerate(reader):
        h, w, _ = frame.shape
        sub_frame = frame[:, int(w * x_start):int(w * x_end)]
        # imageio loads RGB by default
        rgb = np.ascontiguousarray(sub_frame)
        res = pose_model.process(rgb)
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append({"frame": f_idx, "landmark": i, "x": lm.x, "y": -lm.y, "z": lm.z, "visibility": lm.visibility})
    reader.close()
    pose_model.close()
    
    df = pd.DataFrame(rows)
    path = os.path.join(RAW_KEYPOINT_DIR, f"L을가져가_{region_name}.npz")
    np.savez(path, data=df.to_numpy())
    print(f"📌 Saved {region_name} -> {path} ({len(df)} rows)")
    return df

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ Video not found at {VIDEO_PATH}")
        return

    extract_region("person", 0.0, 0.5)
    extract_region("character", 0.5, 1.0)
    print("✅ Successfully separated Person and Character keypoints!")

if __name__ == "__main__":
    main()
