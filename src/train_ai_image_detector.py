"""
Pipeline complet : détection d'images réelles vs générées par IA

"""

import os
import hashlib
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torchvision.transforms as T
import torchvision.models as models
import io
import random

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
DATA_DIR = "data"
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TRAIN_IMG_DIR = DATA_DIR
COL_FILENAME = "file_name"   
COL_LABEL = "label"          
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
COL_TEST_ID = "id"
IMG_SIZE = 224
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==================================================================
# ÉTAPE 1 — Vérifier l'intégrité des images
# ==================================================================

def check_images_integrity(df, img_dir, filename_col):
    """Retourne la liste des fichiers cassés/manquants."""
    broken = []
    for fname in df[filename_col]:
        path = os.path.join(img_dir, fname)
        if not os.path.exists(path):
            broken.append((fname, "manquant"))
            continue
        try:
            with Image.open(path) as img:
                img.verify()  # vérifie que le fichier n'est pas corrompu
        except Exception as e:
            broken.append((fname, str(e)))
    return broken


# ==================================================================
# ÉTAPE 2 — Vérifier l'équilibre des classes
# ==================================================================

def check_class_balance(df, label_col):
    counts = df[label_col].value_counts()
    print("Répartition des classes :")
    print(counts)
    print(f"Ratio : {counts.min() / counts.max():.2f} (1.0 = parfaitement équilibré)")
    return counts


# ==================================================================
# ÉTAPE 3 — Détecter les doublons / fuite de données (data leakage)
# ==================================================================

def find_duplicates(df, img_dir, filename_col):
    """Hash MD5 de chaque image pour repérer les doublons exacts."""
    hashes = {}
    duplicates = []
    for fname in df[filename_col]:
        path = os.path.join(img_dir, fname)
        try:
            with open(path, "rb") as f:
                h = hashlib.md5(f.read()).hexdigest()
        except FileNotFoundError:
            continue
        if h in hashes:
            duplicates.append((fname, hashes[h]))
        else:
            hashes[h] = fname
    return duplicates


# ==================================================================
# ÉTAPE 4 — Split train / validation (stratifié)
# ==================================================================

def split_data(df, label_col, val_size=0.15, seed=42):
    train_df, val_df = train_test_split(
        df, test_size=val_size, stratify=df[label_col], random_state=seed
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


# ==================================================================
# ÉTAPE 5 — Resize + normalisation + augmentation
# ==================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomJPEGCompression:
    """Recompresse l'image en JPEG à qualité aléatoire, pour empêcher le
    modèle d'utiliser la compression (JPEG vs PNG) comme raccourci au lieu
    du vrai contenu visuel."""
    def __init__(self, quality_range=(30, 95)):
        self.quality_range = quality_range

    def __call__(self, img):
        quality = random.randint(*self.quality_range)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


train_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    RandomJPEGCompression(quality_range=(30, 95)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=10),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ==================================================================
# ÉTAPE 6 — Dataset PyTorch personnalisé
# ==================================================================

class AIImageDataset(Dataset):
    def __init__(self, df, img_dir, filename_col, label_col, transform):
        self.df = df
        self.img_dir = img_dir
        self.filename_col = filename_col
        self.label_col = label_col
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row[self.filename_col])
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        label = torch.tensor(row[self.label_col], dtype=torch.long)
        return image, label


# ==================================================================
# ÉTAPE 7 — Modèle : transfer learning (EfficientNet-B0 pré-entraîné)
# ==================================================================


def build_model():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    # On remplace la dernière couche (1000 classes ImageNet -> 2 classes)
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, 2)
    return model.to(DEVICE)


# ==================================================================
# ÉTAPE 8 — Boucle d'entraînement
# ==================================================================

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


# ==================================================================
# MAIN
# ==================================================================
if __name__ == "__main__":
    df = pd.read_csv(TRAIN_CSV)
    print(df.head())  # vérifie les noms de colonnes ici en premier !

    # --- nettoyage / vérifications ---
    broken = check_images_integrity(df, TRAIN_IMG_DIR, COL_FILENAME)
    print(f"Images cassées/manquantes : {len(broken)}")
    df = df[~df[COL_FILENAME].isin([b[0] for b in broken])]  # on les retire

    check_class_balance(df, COL_LABEL)

    dupes = find_duplicates(df, TRAIN_IMG_DIR, COL_FILENAME)
    print(f"Doublons exacts trouvés : {len(dupes)}")

    # --- split ---
    train_df, val_df = split_data(df, COL_LABEL)

    # --- datasets & loaders ---
    train_ds = AIImageDataset(train_df, TRAIN_IMG_DIR, COL_FILENAME, COL_LABEL, train_transform)
    val_ds = AIImageDataset(val_df, TRAIN_IMG_DIR, COL_FILENAME, COL_LABEL, val_transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # --- modèle & entraînement ---
    model = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    N_EPOCHS = 5
    for epoch in range(N_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        print(f"Epoch {epoch+1}/{N_EPOCHS} — "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    torch.save(model.state_dict(), "model.pth")
    print("Modèle sauvegardé dans model.pth")