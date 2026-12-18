
import os
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from importlib import import_module

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints" / "test"

# Import ActionMLP from p3_train_mlp
import sys
sys.path.insert(0, str(ROOT / "scripts"))
ActionMLP = import_module("p3_train_mlp").ActionMLP

def load_raw_keypoints(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames = []
    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        points = group[["x", "y", "z"]].to_numpy(dtype=np.float32)
        if points.shape == (33, 3):
            frames.append(points)
    return np.asarray(frames, dtype=np.float32)

def create_sequences(motion, seq_length=30, stride=15):
    sequences = []
    for start in range(0, len(motion) - seq_length + 1, stride):
        clip = motion[start:start + seq_length]
        sequences.append(clip.reshape(seq_length, 99))
    return np.asarray(sequences, dtype=np.float32)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    model = ActionMLP(num_classes=len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    test_files = sorted(TEST_KEYPOINT_DIR.glob("*.npz"))
    
    print("\n" + "="*30)
    print("DEMO TEST RESULTS")
    print("="*30)

    for test_file in test_files:
        motion = load_raw_keypoints(test_file)
        if len(motion) < 30:
            print(f"\nSkipping {test_file.name}: Too short")
            continue
            
        sequences = create_sequences(motion)
        X = torch.from_numpy(sequences).to(device)

        with torch.no_grad():
            logits = model(X)
            probabilities = torch.softmax(logits, dim=1)
            avg_probs = probabilities.mean(dim=0)

        predicted_id = avg_probs.argmax().item()
        predicted_label = id_to_label[predicted_id]
        confidence = avg_probs[predicted_id].item()

        print(f"\n[File]: {test_file.name}")
        print(f"  Predicted: {predicted_label} ({confidence:.2%})")
        for i, prob in enumerate(avg_probs):
            print(f"    - {id_to_label[i]}: {prob.item():.4f}")

if __name__ == "__main__":
    main()
