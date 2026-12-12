# Human Action Recognition Project (Final Project)

## 01. Dataset
### Problem & Labels
- **Objective**: Identify human actions from video sequences using skeleton keypoints.
- **Labels**: [To be filled: e.g., Standing, Walking, Sitting] (At least 3 classes required).

### Data Acquisition & Construction
- **Source**: Video data recorded at [Location] with [Person].
- **Feature Extraction**: 
  - Utilized **MediaPipe BlazePose** to extract 33 3D landmarks (x, y, z) per frame.
  - Total features per frame: 33 * 3 = 99.
- **Data Structure**:
  - Sequence Length: 30 frames.
  - Stride: 15 frames.
  - Data stored in `.npz` and converted to `.npy` for training.

## 02. Model & Experiments
### Experiment Story
- Initial attempt with [Baseline Model] showed [Result].
- Refined the model to a Multi-Layer Perceptron (MLP) for temporal sequence classification.

### Fundamentals
- **Architecture**: `ActionMLP`
  - Input Layer: 30 frames * 99 features = 2970 units.
  - Hidden Layers: 128 (ReLU) -> 64 (ReLU).
  - Output Layer: [Number of Classes] (Softmax/Logits).
- **Hyperparameters**:
  - Batch Size: 16
  - Epochs: 30
  - Learning Rate: 0.001
  - Optimizer: Adam

## 03. Analysis & Visualization
### Results
- Training Accuracy: [Value]%
- Validation Accuracy: [Value]%

### Failure Analysis & Visualization
- Confusion Matrix: [Insert Image Path]
- Analysis: [To be filled: e.g., Misclassified 'Sitting' as 'Standing' due to camera angle].

## 04. Reproducibility
### GitHub Repository Structure
```text
/
├── README.md
├── .gitignore
├── environment.yml
├── UnityProject/          # Unity source for visualization & extraction
└── AI_ML_Python/         # Python source for training & inference
    ├── data/
    ├── scripts/
    └── models/
```

### Installation
1. Clone the repository:
   ```bash
   git clone [Repo URL]
   ```
2. Set up the Python environment:
   ```bash
   conda env create -f environment.yml
   conda activate ai_ml_final
   ```

### How to Run
1. **Data Extraction (Unity)**: Open `UnityProject` and run `BlazePose` scene to extract `.npz` keypoints.
2. **Preprocessing**:
   ```bash
   python AI_ML_Python/scripts/p2_create_dataset.py
   ```
3. **Training**:
   ```bash
   python AI_ML_Python/scripts/p3_train_mlp.py
   ```
4. **Inference**:
   ```bash
   python AI_ML_Python/scripts/p4_predict.py
   ```

---
*Created for AI/ML Final Project.*
