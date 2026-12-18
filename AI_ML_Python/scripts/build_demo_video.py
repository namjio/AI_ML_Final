"""Build the 1–3 minute demo from the held-out test videos.

Each unseen test clip is shown with its own class name on the picture.
The same frames are then replayed as the skeleton from the joint coordinates
exported for Unity. One clip is correct and the other two are failures.
There is no model explanation, only the class names and the labels.
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from importlib import import_module

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))
ActionMLP = import_module("p3_train_mlp").ActionMLP

ASSET_DIR = REPO / "templates" / "assets"
VIDEO_OUT = REPO / "templates" / "demo.mp4"
UNITY_OUT = ROOT / "data" / "output"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
DATA_DIR = ROOT / "data" / "dataset"
TEST_VIDEO_DIR = ROOT / "data" / "raw_videos" / "test"
TEST_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints" / "test"
KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"

FONT = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 42)
FONT_SM = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 28)
FONT_BD = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 40)
FONT_CLASS = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 48)
FONT_CARD = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 72)
FONT_CARD_SM = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 42)

NAMES = {
    "leg_exercise": "다리 운동",
    "neck_exercise": "목 운동",
    "side_stretch": "옆구리 운동",
}
ORDER = ["leg_exercise", "neck_exercise", "side_stretch"]
# start, end: the part of each unseen test video where the body stays in frame.
CLIPS = (
    ("test_01.mp4", "test_01.npz", "leg_exercise", 76, 338, 200),
    ("test_03.mp4", "test_03.npz", "neck_exercise", 100, 393, 240),
    ("test_05.mp4", "test_05.npz", "side_stretch", 167, 400, 280),
)
INTRO_SECONDS = 6
CLASS_CARD_SECONDS = 3
BLUE = (0, 108, 184)
DARK = (20, 28, 36)
RED = (196, 48, 48)
GREEN = (20, 122, 82)


def load_motion(npz_path):
    raw = np.load(npz_path, allow_pickle=True)["data"]
    frame = pd.DataFrame(
        raw, columns=["frame", "landmark", "x", "y", "z", "visibility"]
    )
    items = []
    for frame_id, group in frame.groupby("frame"):
        group = group.sort_values("landmark")
        points = group[["x", "y", "z"]].to_numpy(dtype=np.float32)
        if points.shape == (33, 3):
            items.append((int(frame_id), points))
    items.sort(key=lambda item: item[0])
    return items


def window_probabilities(items, model, device):
    coords = np.stack([points.reshape(99) for _, points in items])
    probabilities = np.zeros((len(items), 3), dtype=np.float32)
    counts = np.zeros(len(items), dtype=np.float32)
    if len(items) < 30:
        return probabilities, counts
    windows = []
    for start in range(0, len(items) - 30 + 1, 15):
        windows.append(coords[start:start + 30])
    batch = torch.tensor(np.stack(windows), dtype=torch.float32, device=device)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1).cpu().numpy()
    for index, start in enumerate(range(0, len(items) - 30 + 1, 15)):
        probabilities[start:start + 30] += probs[index]
        counts[start:start + 30] += 1
    return probabilities, counts


def prediction_by_frame(items, probabilities, counts):
    mapping = {}
    for index, (frame_id, _) in enumerate(items):
        if counts[index] == 0:
            continue
        probs = probabilities[index] / counts[index]
        mapping[frame_id] = probs
    return mapping


def draw_center(draw, text, font, y, fill, width):
    box = draw.textbbox((0, 0), text, font=font)
    x = (width - (box[2] - box[0])) / 2
    draw.text((x, y), text, font=font, fill=fill)


def title_card(text_lines, fps, seconds, size=(1920, 1080), align="center"):
    width, height = size
    image = Image.new("RGB", size, (244, 247, 248))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, width, 18], fill=BLUE)
    gap = 26
    sizes = []
    for text, font, _fill in text_lines:
        box = draw.textbbox((0, 0), text, font=font)
        sizes.append((box[2] - box[0], box[3] - box[1]))
    block_w = max(item_w for item_w, _item_h in sizes)
    block_h = sum(item_h for _item_w, item_h in sizes) + gap * (len(text_lines) - 1)
    y = (height - block_h) / 2 - 12
    list_w = max((item_w for item_w, _item_h in sizes[1:]), default=block_w)
    x_list = (width - list_w) / 2
    for index, ((text, font, fill), (text_w, text_h)) in enumerate(zip(text_lines, sizes)):
        if align == "center" or index == 0:
            x = (width - text_w) / 2
        else:
            x = x_list
        draw.text((x, y), text, font=font, fill=fill)
        y += text_h + gap
    frame = np.asarray(image)
    return [frame for _ in range(int(round(fps * seconds)))]


BONES = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
    (0, 11), (0, 12),
]
USED_JOINTS = sorted({index for bone in BONES for index in bone})


def export_unity_csv(motion, output_path):
    rows = []
    for frame_id, pose in enumerate(motion):
        for joint_id, (x, y, z) in enumerate(pose):
            rows.append([frame_id, joint_id, float(x), float(y), float(z), 1.0])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows, columns=["frame", "landmark", "x", "y", "z", "visibility"]
    ).to_csv(output_path, index=False)
    print(f"Unity CSV: {output_path}")


def project_pose(points, width=1920, height=1080, scale=520.0):
    yaw = np.deg2rad(25)
    x = points[:, 0] * np.cos(yaw) + points[:, 2] * np.sin(yaw)
    y = points[:, 1]
    screen_x = width / 2 + x * scale
    screen_y = height / 2 + 10 - y * scale
    return np.stack([screen_x, screen_y], axis=1)


def draw_skeleton(points):
    image = Image.new("RGB", (1920, 1080), (14, 22, 32))
    draw = ImageDraw.Draw(image)
    screen = project_pose(points)
    for step in range(-4, 5):
        y = 860 + step * 28
        color = (32, 48, 64) if step else (58, 86, 112)
        draw.line([(520, y), (1400, y)], fill=color, width=2)
    for a, b in BONES:
        draw.line(
            [(screen[a, 0], screen[a, 1]), (screen[b, 0], screen[b, 1])],
            fill=(255, 196, 64),
            width=8,
        )
    for joint in USED_JOINTS:
        x, y = screen[joint]
        radius = 9 if joint == 0 else 7
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=(80, 190, 255))
    return image


BAR_H = 100


def prediction_chip(image, probs, show_test=False, badge=None):
    """Top-left label used by pose demos: predicted action, then one confidence."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    pred_id = int(np.argmax(probs))
    lines = []
    if show_test:
        lines.append(("테스트 영상", FONT_SM, (176, 210, 232, 255)))
    lines.append((f"예측  {NAMES[ORDER[pred_id]]}", FONT_CLASS, (255, 255, 255, 255)))
    lines.append((f"{float(probs[pred_id]):.0%}", FONT_BD, (255, 214, 90, 255)))
    if badge:
        color = (186, 230, 210, 255) if badge == "정답" else (255, 186, 186, 255)
        lines.append((badge, FONT_BD, color))
    sizes = []
    for text, font, _fill in lines:
        box = draw.textbbox((0, 0), text, font=font)
        sizes.append((box[2] - box[0], box[3] - box[1]))
    pad_x, pad_y, gap = 26, 18, 8
    chip_w = max(item_w for item_w, _item_h in sizes) + pad_x * 2
    chip_h = sum(item_h for _item_w, item_h in sizes) + gap * (len(lines) - 1) + pad_y * 2
    origin = (32, 32)
    draw.rounded_rectangle(
        [origin[0], origin[1], origin[0] + chip_w, origin[1] + chip_h],
        radius=18,
        fill=(14, 22, 32, 220),
    )
    y = origin[1] + pad_y
    for (text, font, fill), (_text_w, text_h) in zip(lines, sizes):
        draw.text((origin[0] + pad_x, y), text, font=font, fill=fill)
        y += text_h + gap
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def fit_video_frame(rgb):
    """Scale the test picture to the frame. The label sits in the top-left corner."""
    canvas = Image.new("RGB", (1920, 1080), (14, 22, 32))
    source = Image.fromarray(rgb)
    scale = min(1920 / source.width, 1080 / source.height)
    resized = source.resize(
        (max(1, int(source.width * scale)), max(1, int(source.height * scale))),
        Image.BILINEAR,
    )
    x = (1920 - resized.width) // 2
    y = (1080 - resized.height) // 2
    canvas.paste(resized, (x, y))
    return canvas


def label_video(rgb, probs):
    return prediction_chip(fit_video_frame(rgb), probs, show_test=True)


def label_skeleton(points, truth_key, probs):
    """Draw the joint pose with the same fixed prediction chip."""
    pred_id = int(np.argmax(probs))
    badge = "정답" if ORDER[pred_id] == truth_key else "오답"
    return prediction_chip(draw_skeleton(points), probs, badge=badge)


def read_video_range(path, start, end):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {path}")
    frames = []
    index = 0
    try:
        while index < end:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= start:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            index += 1
    finally:
        capture.release()
    if len(frames) != end - start:
        raise RuntimeError(f"{path.name}: expected {end - start} frames, got {len(frames)}")
    return frames


def poses_for_range(npz_path, start, end):
    by_id = dict(load_motion(npz_path))
    poses = []
    last = None
    for frame_id in range(start, end):
        if frame_id in by_id:
            last = by_id[frame_id]
        if last is not None:
            poses.append(last)
    if not poses:
        raise RuntimeError(f"No joints between {start} and {end} in {npz_path.name}")
    return poses


def save_confusion(matrix, path, title):
    from matplotlib import font_manager
    font_manager.fontManager.addfont(r"C:\Windows\Fonts\malgun.ttf")
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    labels = [NAMES[key] for key in ORDER]
    fig, ax = plt.subplots(figsize=(7.4, 5.8), dpi=160)
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(3), labels, fontsize=12)
    ax.set_yticks(range(3), labels, fontsize=12)
    ax.set_xlabel("예측", fontsize=13, labelpad=8)
    ax.set_title(title, fontsize=15, pad=12)
    for row in range(3):
        for col in range(3):
            value = int(matrix[row, col])
            color = "white" if value > matrix.max() / 2 else "#1F2933"
            ax.text(col, row, str(value), ha="center", va="center", color=color, fontsize=16)
    fig.subplots_adjust(left=0.24, right=0.97, bottom=0.16, top=0.90)
    fig.savefig(path)
    plt.close(fig)


def collect_metrics(model, device):
    labels = np.load(DATA_DIR / "y_val.npy")
    features = np.load(DATA_DIR / "X_val.npy")
    with torch.no_grad():
        predicted = model(torch.tensor(features, dtype=torch.float32)).argmax(1).numpy()
    val_cm = np.zeros((3, 3), dtype=int)
    for truth, pred in zip(labels, predicted):
        val_cm[int(truth), int(pred)] += 1

    test_cm = np.zeros((3, 3), dtype=int)
    videos = []
    frame_maps = {}
    for video_name, npz_name, truth_key, _start, _end, _still in CLIPS:
        items = load_motion(TEST_KEYPOINT_DIR / npz_name)
        probabilities, counts = window_probabilities(items, model, device)
        mapping = prediction_by_frame(items, probabilities, counts)
        frame_maps[video_name] = mapping
        truth_id = ORDER.index(truth_key)
        covered = [probs for probs in mapping.values()]
        if covered:
            mean = np.mean(covered, axis=0)
            for probs in covered:
                test_cm[truth_id, int(probs.argmax())] += 1
        else:
            mean = np.zeros(3, dtype=np.float32)
        pred_id = int(mean.argmax()) if covered else -1
        videos.append(
            {
                "file": video_name,
                "truth": truth_key,
                "pred": ORDER[pred_id] if pred_id >= 0 else None,
                "confidence": float(mean[pred_id]) if pred_id >= 0 else 0.0,
                "probs": [float(value) for value in mean],
                "windows": int(sum(counts > 0)),
            }
        )

    train_y = np.load(DATA_DIR / "y_train.npy")
    val_y = np.load(DATA_DIR / "y_val.npy")
    metrics = {
        "train_counts": [int((train_y == i).sum()) for i in range(3)],
        "val_counts": [int((val_y == i).sum()) for i in range(3)],
        "val_acc": float((predicted == labels).mean()),
        "val_cm": val_cm.tolist(),
        "test_cm": test_cm.tolist(),
        "videos": videos,
        "val_videos": {
            "leg_exercise": "leg_04",
            "neck_exercise": "neck_03",
            "side_stretch": "side_06",
        },
    }
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion(val_cm, ASSET_DIR / "cm_val.png", "검증 프레임 혼동 행렬")
    save_confusion(test_cm, ASSET_DIR / "cm_test.png", "테스트 프레임 혼동 행렬")
    (ASSET_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics, frame_maps


def grab_still(motion, frame_index, truth_key, probs, out_path):
    image = label_skeleton(motion[frame_index], truth_key, probs)
    Image.fromarray(image).save(out_path, quality=95)


def write_demo(metrics):
    import imageio.v2 as imageio

    fps = 30
    writer = imageio.get_writer(
        VIDEO_OUT,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_params=["-pix_fmt", "yuv420p"],
    )
    written = 0
    try:
        intro = title_card(
            [
                ("동작 클래스", FONT_CARD, BLUE),
                ("1   다리 운동", FONT_CARD_SM, DARK),
                ("2   목 운동", FONT_CARD_SM, DARK),
                ("3   옆구리 운동", FONT_CARD_SM, DARK),
            ],
            fps,
            INTRO_SECONDS,
            align="block",
        )
        for frame in intro:
            writer.append_data(frame)
        written += len(intro)

        by_file = {item["file"]: item for item in metrics["videos"]}
        prepared = []
        for video_name, npz_name, truth_key, start, end, _still in CLIPS:
            probs = np.array(by_file[video_name]["probs"], dtype=np.float32)
            poses = poses_for_range(TEST_KEYPOINT_DIR / npz_name, start, end)
            export_unity_csv(
                np.stack(poses),
                UNITY_OUT / f"{Path(video_name).stem}_{truth_key}.csv",
            )
            prepared.append((video_name, truth_key, start, end, probs, poses))

        for video_name, truth_key, start, end, probs, _poses in prepared:
            card = title_card(
                [
                    ("테스트 영상", FONT_CARD, BLUE),
                    (NAMES[truth_key], FONT_CARD_SM, DARK),
                ],
                fps,
                CLASS_CARD_SECONDS,
            )
            for frame in card:
                writer.append_data(frame)
            written += len(card)
            video_frames = read_video_range(TEST_VIDEO_DIR / video_name, start, end)
            pred_name = NAMES[ORDER[int(np.argmax(probs))]]
            for rgb in video_frames:
                writer.append_data(label_video(rgb, probs))
            written += len(video_frames)
            print(
                f"  {NAMES[truth_key]} video {len(video_frames)} "
                f"예측 {pred_name} {float(probs.max()):.0%}",
                flush=True,
            )
            del video_frames

        for _video_name, truth_key, _start, _end, probs, poses in prepared:
            card = title_card(
                [(NAMES[truth_key], FONT_CARD, DARK)],
                fps,
                CLASS_CARD_SECONDS,
            )
            for frame in card:
                writer.append_data(frame)
            written += len(card)
            for pose in poses:
                writer.append_data(label_skeleton(pose, truth_key, probs))
            written += len(poses)
    finally:
        writer.close()
    seconds = written / fps
    print(f"Wrote {VIDEO_OUT} ({seconds:.1f}s, {written} frames)")
    if not 60 <= seconds <= 180:
        raise RuntimeError(f"Demo length {seconds:.1f}s is outside 1–3 minutes")


def main():
    device = torch.device("cpu")
    model = ActionMLP(num_classes=3).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    metrics, frame_maps = collect_metrics(model, device)
    print(json.dumps(metrics["videos"], ensure_ascii=False, indent=2))
    print("val_acc", metrics["val_acc"])
    print("val_cm", metrics["val_cm"])
    print("test_cm", metrics["test_cm"])
    by_file = {item["file"]: item for item in metrics["videos"]}
    for video_name, npz_name, truth_key, start, end, _still in CLIPS:
        motion = poses_for_range(TEST_KEYPOINT_DIR / npz_name, start, end)
        grab_still(
            motion,
            len(motion) // 2,
            truth_key,
            np.array(by_file[video_name]["probs"], dtype=np.float32),
            ASSET_DIR / f"shot_{truth_key}.jpg",
        )
    if "--metrics-only" not in sys.argv:
        write_demo(metrics)


if __name__ == "__main__":
    main()
