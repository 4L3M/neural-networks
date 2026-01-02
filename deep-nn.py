import os
import json
import pandas as pd
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIG
# ============================================================
BASE_PATH = os.path.join(os.getcwd(), "dataset")
FOLDS_CSV = os.path.join(BASE_PATH, "Folds.csv")

BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
PATIENCE = 6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# DATASET
# ============================================================
class BreakHisDatasetFromCSV(Dataset):
    def __init__(self, df, base_path, transform=None):
        self.samples = []
        self.transform = transform

        for _, row in df.iterrows():
            path = os.path.join(base_path, row["filename"].replace("/", os.sep))
            if not os.path.exists(path):
                continue

            label = 0 if "benign" in row["filename"] else 1
            self.samples.append((path, label))

        if len(self.samples) == 0:
            raise RuntimeError("Dataset empty!")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

# ============================================================
# TRANSFORMS
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

# ============================================================
# LOAD CSV
# ============================================================
df = pd.read_csv(FOLDS_CSV)
train_df = df[df["grp"] == "train"]
test_df  = df[df["grp"] == "test"]

train_dataset = BreakHisDatasetFromCSV(train_df, BASE_PATH, train_transform)
test_dataset  = BreakHisDatasetFromCSV(test_df, BASE_PATH, test_transform)

train_loader = DataLoader(train_dataset, BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset, BATCH_SIZE)

# ============================================================
# CUSTOM CNN (NO PRETRAINED)
# ============================================================
class DeepCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(),
                nn.MaxPool2d(2)
            )

        self.features = nn.Sequential(
            block(3, 32),     # 224 → 112
            block(32, 64),    # 112 → 56
            block(64, 128),   # 56 → 28
            block(128, 256),  # 28 → 14
            block(256, 512)   # 14 → 7
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# ============================================================
# LOSS WITH CLASS WEIGHTS + LABEL SMOOTHING
# ============================================================
labels = [l for _, l in train_dataset.samples]
neg, pos = labels.count(0), labels.count(1)

weights = torch.tensor([1/neg, 1/pos], dtype=torch.float).to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=weights,
    label_smoothing=0.1
)

model = DeepCNN().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=3)

# ============================================================
# TRAINING
# ============================================================
metrics_log = []
best_loss = float("inf")
early_counter = 0

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---------------- VALIDATION ----------------
    model.eval()
    val_loss = 0
    y_true, y_pred, y_prob = [], [], []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)

            loss = criterion(out, y)
            val_loss += loss.item()

            probs = F.softmax(out, 1)[:,1]
            preds = torch.argmax(out, 1)

            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_prob.extend(probs.cpu().numpy())

    val_loss /= len(test_loader)
    scheduler.step(val_loss)

    cm = confusion_matrix(y_true, y_pred)

    epoch_metrics = {
        "epoch": epoch+1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_prob),
        "specificity": cm[0,0] / cm[0].sum()
    }

    metrics_log.append(epoch_metrics)

    print(epoch_metrics)

    # EARLY STOPPING
    if val_loss < best_loss:
        best_loss = val_loss
        early_counter = 0
        torch.save(model.state_dict(), "best_custom_cnn.pth")
    else:
        early_counter += 1
        if early_counter >= PATIENCE:
            print("🛑 Early stopping")
            break

# ============================================================
# SAVE METRICS
# ============================================================
pd.DataFrame(metrics_log).to_csv("metrics_breakhis_all_mag.csv", index=False)

with open("metrics_breakhis_all_mag.json", "w") as f:
    json.dump(metrics_log, f, indent=4)

print("\n✅ DONE — metrics saved, model saved")
