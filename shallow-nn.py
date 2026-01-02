import kagglehub
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import matplotlib.pyplot as plt

import os

# =======================
# 1. POBRANIE DANYCH
# =======================
path = kagglehub.dataset_download(
    "utkarshx27/breast-cancer-wisconsin-diagnostic-dataset"
)

print("Files:", os.listdir(path))
print("Path to dataset files:", path)

df = pd.read_csv(path + "/brca.csv")
print(df.head())

# =======================
# 2. PRZYGOTOWANIE DANYCH
# =======================

# Usunięcie sztucznej kolumny indeksu
df = df.drop(columns=["Unnamed: 0"])

# Etykiety: y -> M=1, B=0
y = df["y"].map({"M": 1, "B": 0}).values.reshape(-1, 1)

# Cechy wejściowe (30 cech)
X = df.drop(columns=["y"]).values

# Standaryzacja
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Podział train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("X shape:", X.shape)
print("y shape:", y.shape)

# =======================
# 3. FUNKCJE AKTYWACJI
# =======================
def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# =======================
# 4. PŁYTKA SIEĆ NEURONOWA
#    momentum + adaptive LR + mini-batch
# =======================
class ShallowNeuralNetwork:
    def __init__(
        self,
        input_size,
        hidden_size,
        learning_rate=0.05,
        momentum=0.9,
        lr_decay=0.98
    ):
        self.lr = learning_rate
        self.momentum = momentum
        self.lr_decay = lr_decay

        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, 1) * 0.01
        self.b2 = np.zeros((1, 1))

        # Momentum (prędkości)
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = sigmoid(self.Z2)

        return self.A2

    def backward(self, X, y, y_pred):
        m = X.shape[0]

        dZ2 = y_pred - y
        dW2 = (self.A1.T @ dZ2) / m
        db2 = np.mean(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(self.Z1)
        dW1 = (X.T @ dZ1) / m
        db1 = np.mean(dZ1, axis=0, keepdims=True)

        # Momentum update
        self.vW2 = self.momentum * self.vW2 - self.lr * dW2
        self.vb2 = self.momentum * self.vb2 - self.lr * db2
        self.vW1 = self.momentum * self.vW1 - self.lr * dW1
        self.vb1 = self.momentum * self.vb1 - self.lr * db1

        self.W2 += self.vW2
        self.b2 += self.vb2
        self.W1 += self.vW1
        self.b1 += self.vb1

    def train(self, X, y, epochs=200, batch_size=32):
        for epoch in range(epochs):
            idx = np.random.permutation(len(X))
            X_shuffled = X[idx]
            y_shuffled = y[idx]

            for i in range(0, len(X), batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]

                y_pred = self.forward(X_batch)
                self.backward(X_batch, y_batch, y_pred)

            # adaptacyjny learning rate
            self.lr *= self.lr_decay

            if epoch % 10 == 0:
                loss = -np.mean(
                    y_batch * np.log(y_pred + 1e-8) +
                    (1 - y_batch) * np.log(1 - y_pred + 1e-8)
                )
                print(f"Epoka {epoch}, loss={loss:.4f}, lr={self.lr:.5f}")

    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)

# =======================
# 5. TRENING I TEST
# =======================
nn = ShallowNeuralNetwork(
    input_size=X_train.shape[1],
    hidden_size=16,
    learning_rate=0.05,
    momentum=0.9,
    lr_decay=0.98
)

nn.train(X_train, y_train, epochs=200, batch_size=32)

y_pred = nn.predict(X_test)

acc = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy : {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()

plt.xticks([0, 1], ["Benign", "Malignant"])
plt.yticks([0, 1], ["Benign", "Malignant"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.show()
