"""
Pipeline complet : détection d'images réelles vs générées par IA
==================================================================
Structure de données attendue (d'après ton dossier) :
    data/
        train.csv          -> colonnes: file_name, label (0=réel, 1=IA)  [adapte si différent]
        test.csv            -> colonnes: file_name
        train_data/         -> images d'entraînement
        test_data_v2/       -> images de test

Avant de lancer : vérifie les vrais noms de colonnes avec
    pd.read_csv("data/train.csv").head()
et adapte COL_FILENAME / COL_LABEL en dessous si besoin.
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
# IMPORTANT : la colonne file_name contient déjà "train_data/xxx.jpg",
# donc TRAIN_IMG_DIR = "data" (le dossier parent), pas "data/train_data"
TRAIN_IMG_DIR = DATA_DIR
COL_FILENAME = "file_name"   # confirmé sur ton CSV
COL_LABEL = "label"          # confirmé sur ton CSV
# Le test.csv utilise "id" comme nom de colonne (pas "file_name"), et
# contient déjà "test_data_v2/xxx.jpg" — à utiliser si tu génères des
# prédictions sur le test set plus tard.
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
COL_TEST_ID = "id"
IMG_SIZE = 224
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==================================================================
# ÉTAPE 1 — Vérifier l'intégrité des images
# ==================================================================
# POURQUOI : un fichier corrompu ou tronqué fait planter l'entraînement
# en pleine boucle (souvent après 1h de calcul...). On le détecte AVANT.
#
# UNIVERSEL ? OUI. Fais toujours ça, sur n'importe quel dataset d'images,
# peu importe la tâche (classification, détection, segmentation...).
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
# POURQUOI : si tu as 90% "réel" et 10% "IA", un modèle qui prédit
# toujours "réel" a 90% d'accuracy sans avoir rien appris. C'est le
# piège n°1 en classification binaire — l'accuracy seule ment.
#
# UNIVERSEL ? OUI pour la VÉRIFICATION (toujours regarder l'équilibre).
# Le TRAITEMENT (oversampling, class weights...) ne s'applique que
# SI le déséquilibre existe — pas systématique.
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
# POURQUOI : c'est LE point critique pour un dataset "réel vs IA".
# Si des images quasi-identiques (même photo, juste recompressée)
# se retrouvent à la fois dans train et dans val/test, le modèle peut
# "mémoriser" au lieu d'apprendre à généraliser. Le score de validation
# devient alors trompeur (trop optimiste).
#
# UNIVERSEL ? OUI comme vérification de base, mais ELLE COMPTE PLUS ICI
# que dans une tâche classique (ex: chats vs chiens), car les
# générateurs IA produisent parfois des variantes très proches d'une
# même image de base.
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
# POURQUOI : le train sert à apprendre, le val sert à surveiller le
# surapprentissage PENDANT l'entraînement (jamais utilisé pour ajuster
# les poids directement). "Stratifié" = on garde la même proportion
# réel/IA dans les deux sous-ensembles.
#
# UNIVERSEL ? OUI, absolument systématique dans toute tâche supervisée.
# ==================================================================

def split_data(df, label_col, val_size=0.15, seed=42):
    train_df, val_df = train_test_split(
        df, test_size=val_size, stratify=df[label_col], random_state=seed
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


# ==================================================================
# ÉTAPE 5 — Resize + normalisation + augmentation
# ==================================================================
# POURQUOI :
#  - Resize (224x224) : le CNN pré-entraîné (ResNet/EfficientNet)
#    attend une taille fixe précise.
#  - Normalisation (mean/std ImageNet) : le modèle pré-entraîné a été
#    entraîné avec des pixels centrés/réduits selon ces valeurs -
#    si tu ne le fais pas, ses poids "voient" une distribution de
#    pixels différente de celle qu'il connaît, et les performances
#    s'effondrent.
#  - Augmentation (flip, rotation légère, jitter couleur) : appliquée
#    SEULEMENT sur le train, pas sur le val/test. Force le modèle à
#    généraliser sur le vrai signal (fake vs réel) plutôt que sur le
#    cadrage/l'orientation exacte des images vues à l'entraînement.
#
# UNIVERSEL ?
#  - Resize + normalisation : OUI, systématique dès qu'on utilise un
#    modèle pré-entraîné (transfer learning).
#  - Augmentation : OUI en pratique quasi-systématique, mais le TYPE
#    d'augmentation dépend de la tâche. Ici, attention : ÉVITE les
#    augmentations qui modifient la compression JPEG ou le bruit trop
#    fortement, car le signal "fake" peut justement résider dans ces
#    détails fins (artefacts de génération). Reste sur des augmentations
#    géométriques légères (flip horizontal, petite rotation, crop léger).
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
# POURQUOI : fait le lien entre ton CSV (nom de fichier + label) et
# les vraies images sur le disque, en appliquant les transformations
# ci-dessus à la volée.
#
# UNIVERSEL ? OUI, structure quasi-identique pour toute tâche de
# classification d'images à partir d'un CSV + dossier d'images.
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
# POURQUOI : un CNN entraîné from scratch a besoin de millions
# d'images pour apprendre à détecter des bords/textures de base.
# En partant d'un modèle déjà entraîné sur ImageNet, on réutilise ces
# couches basiques (déjà très bonnes) et on ré-entraîne seulement la
# dernière couche (le "classifieur") pour notre tâche à 2 classes.
# Beaucoup plus rapide, et efficace même avec un dataset de taille
# moyenne.
#
# UNIVERSEL ? OUI, c'est l'approche standard dès que ton dataset n'est
# pas gigantesque (des millions d'images) — donc quasi toujours en
# pratique/hackathon.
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
# UNIVERSEL ? OUI, structure standard (forward -> loss -> backward ->
# update) pour n'importe quel entraînement supervisé en PyTorch.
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