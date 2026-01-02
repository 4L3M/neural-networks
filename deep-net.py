import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# 1️⃣ Ścieżka do datasetu
base_path = os.path.join(os.getcwd(), "dataset")
folds_csv = os.path.join(base_path, "Folds.csv")

print("=" * 80)
print("BREAKHIS DATASET - LOADING FROM Folds.csv (ALL MAGNIFICATIONS)")
print("=" * 80)
print(f"Base path: {base_path}")
print(f"Folds CSV: {folds_csv}")

# 2️⃣ Wczytaj Folds. csv
df = pd.read_csv(folds_csv)
print(f"\n✓ Loaded Folds.csv with {len(df)} entries")
print(f"Columns: {list(df.columns)}")

# Statystyki
print(f"\nDataset statistics:")
print(f"  Total images: {len(df)}")
print(f"  Magnifications: {sorted(df['mag'].unique())}")
print(f"  Groups: {df['grp'].unique()}")

# Policz klasy (benign vs malignant z filename)
df['class'] = df['filename'].apply(lambda x: 'benign' if '/benign/' in x else 'malignant')
print(f"\nClass distribution (all magnifications):")
print(df['class'].value_counts())
print(f"\nBy magnification:")
print(df.groupby(['mag', 'class']).size())


# 3️⃣ Dataset używający Folds.csv - WSZYSTKIE POWIĘKSZENIA
class BreakHisDatasetFromCSV(Dataset):
    def __init__(self, df, base_path, transform=None, use_all_magnifications=True, magnification=None):
        """
        Dataset loader używający Folds.csv

        Args:
            df: DataFrame z Folds.csv
            base_path: ścieżka bazowa do datasetu
            transform: transformacje obrazów
            use_all_magnifications: True = użyj wszystkich, False = tylko konkretne powiększenie
            magnification: jeśli use_all_magnifications=False, wybierz 40, 100, 200, lub 400
        """
        self.base_path = base_path
        self.transform = transform
        self.samples = []

        # Filtruj po powiększeniu (lub użyj wszystkich)
        if use_all_magnifications:
            df_filtered = df.copy()
            print(f"\n🔍 Loading ALL magnifications")
        else:
            df_filtered = df[df['mag'] == magnification].copy()
            print(f"\n🔍 Loading magnification: {magnification}X")

        print(f"   Found {len(df_filtered)} entries in CSV")

        # Przygotuj samples
        missing_files = 0
        loaded_by_mag = {40: 0, 100: 0, 200: 0, 400: 0}

        for idx, row in df_filtered.iterrows():
            # Ścieżka z CSV - zamień forward slashes na OS-specific separators
            relative_path = row['filename'].replace('/', os.sep)
            full_path = os.path.join(base_path, relative_path)

            # Sprawdź czy plik istnieje
            if not os.path.exists(full_path):
                missing_files += 1
                if missing_files <= 3:  # Pokaż tylko pierwsze 3 brakujące
                    print(f"   ⚠ Missing:  {relative_path}")
                continue

            # Wykryj klasę z ścieżki
            if '/benign/' in row['filename'] or '\\benign\\' in row['filename']:
                label = 0  # benign
            elif '/malignant/' in row['filename'] or '\\malignant\\' in row['filename']:
                label = 1  # malignant
            else:
                continue

            self.samples.append((full_path, label, row['mag']))  # Dodaj też info o powiększeniu
            loaded_by_mag[row['mag']] += 1

        if missing_files > 0:
            print(f"   ⚠ Total missing files: {missing_files}")

        # Statystyki klas
        if len(self.samples) == 0:
            raise ValueError(f"No samples loaded!  Missing {missing_files} files.  Check dataset extraction.")

        labels = [label for _, label, _ in self.samples]
        benign_count = labels.count(0)
        malignant_count = labels.count(1)

        print(f"\n✓ Successfully loaded {len(self.samples)} samples:")
        print(f"  - Benign: {benign_count} ({benign_count / len(self.samples) * 100:.1f}%)")
        print(f"  - Malignant: {malignant_count} ({malignant_count / len(self.samples) * 100:.1f}%)")

        if use_all_magnifications:
            print(f"\n  By magnification:")
            for mag in sorted(loaded_by_mag.keys()):
                count = loaded_by_mag[mag]
                if count > 0:
                    print(f"    - {mag}X: {count} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, mag = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# 4️⃣ Transformacje z data augmentation
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 5️⃣ Użyj WSZYSTKICH zdjęć ze wszystkich powiększeń
print(f"\n" + "=" * 80)
print(f"CREATING DATASETS - ALL MAGNIFICATIONS (40X, 100X, 200X, 400X)")
print("=" * 80)

# Użyj podziału train/test z CSV
train_df = df[df['grp'] == 'train']
test_df = df[df['grp'] == 'test']

print(f"\nUsing CSV split:")
print(f"  Train entries: {len(train_df)}")
print(f"  Test entries: {len(test_df)}")

# Tworzenie datasets - użyj use_all_magnifications=True
train_dataset = BreakHisDatasetFromCSV(train_df, base_path, transform=train_transform, use_all_magnifications=True)
test_dataset = BreakHisDatasetFromCSV(test_df, base_path, transform=test_transform, use_all_magnifications=True)

# DataLoaders
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=0, pin_memory=True)

print(f"\n✓ Train batches: {len(train_loader)}")
print(f"✓ Test batches: {len(test_loader)}")


# 6️⃣ Ulepszona sieć neuronowa
class DeepCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)

        # FC layers
        self.fc1 = nn.Linear(256 * 14 * 14, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 2)

        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 224 -> 112
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 112 -> 56
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # 56 -> 28
        x = self.pool(F.relu(self.bn4(self.conv4(x))))  # 28 -> 14

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


# 7️⃣ Trening
print("\n" + "=" * 80)
print("TRAINING")
print("=" * 80)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Batch size: {batch_size}")
print(f"Total training images: {len(train_dataset)}")
print(f"Total test images:  {len(test_dataset)}\n")

model = DeepCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 'min', patience=3, factor=0.5
)

epochs = 20
best_acc = 0.0
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

for epoch in range(epochs):
    # Training
    model.train()
    running_loss = 0.0
    train_correct = 0
    train_total = 0

    loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

        loop.set_postfix(loss=running_loss / (loop.n + 1), acc=100 * train_correct / train_total)

    avg_train_loss = running_loss / len(train_loader)
    train_acc = 100 * train_correct / train_total

    # Validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    avg_val_loss = val_loss / len(test_loader)
    val_acc = 100 * val_correct / val_total

    # History
    history['train_loss'].append(avg_train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(avg_val_loss)
    history['val_acc'].append(val_acc)

    print(f"\nEpoch [{epoch + 1}/{epochs}]")
    print(f"  Train - Loss: {avg_train_loss:.4f}, Acc: {train_acc:.2f}%")
    print(f"  Val   - Loss: {avg_val_loss:.4f}, Acc: {val_acc:.2f}%")

    # Learning rate scheduling
    scheduler.step(avg_val_loss)

    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), 'best_breakhis_model_all_mag.pth')
        print(f"  ✓ Saved best model with accuracy: {best_acc:.2f}%")
    print()

# 8️⃣ Wizualizacja treningu
print("\n" + "=" * 80)
print("TRAINING HISTORY")
print("=" * 80)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss
ax1.plot(history['train_loss'], 'b-', label='Train Loss', linewidth=2)
ax1.plot(history['val_loss'], 'r-', label='Val Loss', linewidth=2)
ax1.set_title('Loss', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(alpha=0.3)

# Accuracy
ax2.plot(history['train_acc'], 'b-', label='Train Acc', linewidth=2)
ax2.plot(history['val_acc'], 'r-', label='Val Acc', linewidth=2)
ax2.set_title('Accuracy', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('training_history_all_mag.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved training history as 'training_history_all_mag.png'")
plt.show()

# 9️⃣ Testowanie
print("\n" + "=" * 80)
print("FINAL EVALUATION")
print("=" * 80)

model.load_state_dict(torch.load('best_breakhis_model_all_mag.pth'))
model.eval()

all_predictions = []
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Testing"):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

accuracy = 100 * sum([p == l for p, l in zip(all_predictions, all_labels)]) / len(all_labels)

print(f"\n{'=' * 80}")
print(f"RESULTS")
print(f"{'=' * 80}")
print(f"\n✓ Final Test Accuracy: {accuracy:.2f}%")
print(f"✓ Best Validation Accuracy: {best_acc:. 2f}%")

# Classification report
print("\n### Classification Report ###")
print(classification_report(all_labels, all_predictions,
                            target_names=['Benign', 'Malignant'],
                            digits=4))

# Confusion matrix
cm = confusion_matrix(all_labels, all_predictions)
print("\n### Confusion Matrix ###")
print(cm)

# Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
ax1.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
ax1.set_ylabel('True Label')
ax1.set_xlabel('Predicted Label')

# ROC Curve
from sklearn.metrics import roc_curve, auc

probs_malignant = [p[1] for p in all_probs]
fpr, tpr, _ = roc_curve(all_labels, probs_malignant)
roc_auc = auc(fpr, tpr)

ax2.plot(fpr, tpr, 'b-', lw=2, label=f'ROC (AUC = {roc_auc:.4f})')
ax2.plot([0, 1], [0, 1], 'r--', lw=2, label='Random')
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.set_title('ROC Curve', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('evaluation_results_all_mag.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved evaluation as 'evaluation_results_all_mag.png'")
plt.show()

print("\n" + "=" * 80)
print("DONE!  🎉")
print("=" * 80)
print(f"\n📊 Summary:")
print(f"  - Dataset: BreakHis ALL magnifications (40X, 100X, 200X, 400X)")
print(f"  - Train samples: {len(train_dataset)}")
print(f"  - Test samples: {len(test_dataset)}")
print(f"  - Architecture: Deep CNN (4 conv layers + 3 FC layers)")
print(f"  - Optimizer:  Adam with ReduceLROnPlateau scheduler")
print(f"  - Data augmentation: Flips, Rotation, ColorJitter")
print(f"  - Best Val Accuracy: {best_acc:. 2f}%")
print(f"  - Test Accuracy: {accuracy:.2f}%")
print(f"  - AUC-ROC: {roc_auc:.4f}")