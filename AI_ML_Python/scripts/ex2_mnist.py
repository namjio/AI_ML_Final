import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

X_train = train_dataset.data.float().unsqueeze(1) / 255.0
X_test = test_dataset.data.float().unsqueeze(1) / 255.0

y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

train_data = TensorDataset(X_train, y_train)
test_data = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

model = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2, 2),
    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2, 2),
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
    nn.Softmax(dim=1)
)

EPOCHS = 5
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(EPOCHS):
    total_loss = 0.0
    for images, labels in train_loader:
        outputs = model(images)
        loss = -torch.sum(labels * torch.log(outputs.clamp_min(1e-8)), dim=1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    train_loss = total_loss / len(train_loader)

    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            loss = -torch.sum(labels * torch.log(outputs.clamp_min(1e-8)), dim=1).mean()
            val_loss += loss.item()
            predicted = torch.argmax(outputs, dim=1)
            ground_truth = torch.argmax(labels, dim=1)
            correct += (predicted == ground_truth).sum().item()
            total += labels.size(0)

    val_loss /= len(test_loader)
    val_accuracy = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Accuracy: {val_accuracy:.2f}%")

model.eval()
test_images, labels = next(iter(test_loader))
with torch.no_grad():
    outputs = model(test_images)
    predicted = torch.argmax(outputs, dim=1)
    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(test_images[i].squeeze(), cmap="gray")
    plt.title(f"Predicted: {predicted[i].item()}\nActual: {ground_truth[i].item()}", color="green" if predicted[i] == ground_truth[i] else "red")
    plt.axis("off")
plt.tight_layout()
plt.show()
