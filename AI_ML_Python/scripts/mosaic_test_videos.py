"""Mosaic everything except the person in the held-out test videos.

The person mask is the pose silhouette unioned with the joint convex hull.
A still-image pose pass is used when the tracked mask is too small, which
happens when the person steps close to the camera. Keypoints come from that
same pose pass. The saved video keeps the person and pixelates the rest.
"""

import shutil
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
DEFAULT_SRC = Path(r"C:\Users\ashle\OneDrive\새 폴더\OneDrive\바탕 화면\도수 체조 1,3,5번")

BLOCK = 32
MASK_THRESH = 0.15
DILATE = 55
HOLD_FRAMES = 8
MIN_POSE_COVERAGE = 0.08

TRAIN_FILES = (
    ("1번-6.mp4", "leg_exercise", "leg_06", "test_01"),
    ("3번-6.mp4", "neck_exercise", "neck_06", "test_03"),
    ("5번-6.mp4", "side_stretch", "side_06", "test_05"),
)
TEST_FILES = (
    ("1번 테스트 영상.mp4", "test_01"),
    ("3번 테스트 영상.mp4", "test_03"),
    ("5번 테스트 영상.mp4", "test_05"),
)


def soften_mask(mask):
    binary = (mask > MASK_THRESH).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DILATE, DILATE))
    binary = cv2.dilate(binary, kernel)
    soft = cv2.GaussianBlur(binary.astype(np.float32), (11, 11), 0)
    return np.clip(soft, 0.0, 1.0)


def mosaic_background(frame, alpha, block=BLOCK):
    height, width = frame.shape[:2]
    small = cv2.resize(
        frame,
        (max(1, width // block), max(1, height // block)),
        interpolation=cv2.INTER_LINEAR,
    )
    pixelated = cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)
    weight = alpha[..., None]
    mixed = frame.astype(np.float32) * weight + pixelated.astype(np.float32) * (1.0 - weight)
    return mixed.astype(np.uint8)


def coverage(mask):
    if mask is None:
        return 0.0
    return float((mask > MASK_THRESH).mean())


def person_mask(frame, pose_result):
    """Union the pose silhouette with a dilated joint hull.

    The hull keeps a close or partly cropped body when the silhouette is only
    a sliver. Frames with no detected person return None so the room stays mosaicked.
    """
    if pose_result is None:
        return None

    height, width = frame.shape[:2]
    mask = np.zeros((height, width), np.float32)
    found = False

    segmentation = pose_result.segmentation_mask
    if segmentation is not None and coverage(segmentation) > 0:
        mask = np.maximum(mask, (segmentation > MASK_THRESH).astype(np.float32))
        found = True

    landmarks = pose_result.pose_landmarks
    if landmarks is not None:
        points = []
        for landmark in landmarks.landmark:
            if landmark.visibility < 0.15:
                continue
            points.append([
                int(np.clip(landmark.x, 0, 1) * (width - 1)),
                int(np.clip(landmark.y, 0, 1) * (height - 1)),
            ])
        if len(points) >= 3:
            hull = cv2.convexHull(np.array(points, np.int32))
            cv2.fillConvexPoly(mask, hull, 1.0)
            found = True

    if not found:
        return None
    return mask


def select_pose(frame, rgb, video_result, static_pose):
    video_mask = person_mask(frame, video_result)
    if video_mask is not None and float(video_mask.mean()) >= MIN_POSE_COVERAGE:
        return video_result, video_mask

    static_result = static_pose.process(rgb)
    static_mask = person_mask(frame, static_result)
    video_area = 0.0 if video_mask is None else float(video_mask.mean())
    static_area = 0.0 if static_mask is None else float(static_mask.mean())
    if static_area > video_area:
        return static_result, static_mask
    return video_result, video_mask


def append_keypoints(rows, pose_result, frame_idx):
    if pose_result is None or pose_result.pose_world_landmarks is None:
        return
    for index, landmark in enumerate(pose_result.pose_world_landmarks.landmark):
        rows.append(
            {
                "frame": frame_idx,
                "landmark": index,
                "x": landmark.x,
                "y": -landmark.y,
                "z": landmark.z,
                "visibility": landmark.visibility,
            }
        )


def save_keypoints(rows, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    np.savez(output_path, data=frame.to_numpy())


def copy_new_training_videos(src_dir):
    for filename, class_name, stem, old_test_stem in TRAIN_FILES:
        source = src_dir / filename
        video_dest = RAW_VIDEO_DIR / class_name / f"{stem}.mp4"
        keypoint_source = RAW_KEYPOINT_DIR / "test" / f"{old_test_stem}.npz"
        keypoint_dest = RAW_KEYPOINT_DIR / class_name / f"{stem}.npz"
        video_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, video_dest)
        if keypoint_dest.exists():
            print(f"Training clip: {video_dest.name} (keypoints kept)")
        elif keypoint_source.exists():
            shutil.copy2(keypoint_source, keypoint_dest)
            print(f"Training clip: {video_dest.name} (keypoints reused)")
        else:
            print(f"Training clip: {video_dest.name} (keypoints missing)")


def process_test_video(src_path, stem, pose, static_pose):
    capture = cv2.VideoCapture(str(src_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {src_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    video_path = RAW_VIDEO_DIR / "test" / f"{stem}.mp4"
    keypoint_path = RAW_KEYPOINT_DIR / "test" / f"{stem}.npz"
    video_path.parent.mkdir(parents=True, exist_ok=True)

    import imageio.v2 as imageio

    writer = imageio.get_writer(
        video_path,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    )

    rows = []
    previous = [None, HOLD_FRAMES]
    counts = {"pose": 0, "static": 0, "hold": 0, "full": 0}
    preview_dir = Path(r"C:\Users\ashle\AppData\Local\Temp\mosaic_preview")
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_at = {int(total * frac) for frac in (0.15, 0.5, 0.85)}

    frame_idx = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_result = pose.process(rgb)
            pose_result, raw_mask = select_pose(frame, rgb, video_result, static_pose)
            if raw_mask is not None and float(raw_mask.mean()) >= MIN_POSE_COVERAGE:
                source = "static" if pose_result is not video_result else "pose"
                previous[0] = raw_mask
                previous[1] = 0
            elif previous[0] is not None and previous[1] < HOLD_FRAMES:
                raw_mask = previous[0]
                source = "hold"
                previous[1] += 1
            else:
                raw_mask = None
                source = "full"
                previous[1] = HOLD_FRAMES
            counts[source] += 1

            if raw_mask is None:
                output = mosaic_background(frame, np.zeros((height, width), np.float32))
            else:
                output = mosaic_background(frame, soften_mask(raw_mask))

            append_keypoints(rows, pose_result, frame_idx)
            writer.append_data(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))

            if frame_idx in preview_at:
                cv2.imwrite(str(preview_dir / f"out_{stem}_{frame_idx}.jpg"), output)

            frame_idx += 1
            if frame_idx % 100 == 0 or frame_idx == total:
                print(f"  {stem}: {frame_idx}/{total}", flush=True)
    finally:
        capture.release()
        writer.close()

    save_keypoints(rows, keypoint_path)
    detected = len(rows) // 33 if rows else 0
    print(
        f"Saved {video_path.name} {width}x{height} {frame_idx} frames | "
        f"keypoints {detected}/{frame_idx} | {counts}"
    )


def main():
    src_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
    if not src_dir.is_dir():
        raise SystemExit(f"Source folder not found: {src_dir}")

    copy_new_training_videos(src_dir)

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=True,
        smooth_segmentation=True,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    )
    static_pose = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=True,
        min_detection_confidence=0.3,
    )
    try:
        for filename, stem in TEST_FILES:
            print(f"Mosaic {filename}", flush=True)
            process_test_video(src_dir / filename, stem, pose, static_pose)
    finally:
        pose.close()
        static_pose.close()


if __name__ == "__main__":
    main()
