"""
Fusion de CIFAKE avec le dataset actuel + fine-tuning
=======================================================
CIFAKE a une structure en dossiers (pas de CSV) :
    data_cifake/
        train/
            REAL/   -> images réelles
            FAKE/   -> images générées par Stable Diffusion
        test/
            REAL/
            FAKE/

On construit un CSV pour CIFAKE (même format que ton train.csv actuel),
on combine les deux, et on continue l'entraînement à partir du modèle
déjà sauvegardé (model.pth) plutôt que de repartir de zéro.
"""

import os
import glob
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.models as models

# ------------------------------------------------------------------
# ÉTAPE 1 — Vérifier la structure réelle de CIFAKE après téléchargement
# ------------------------------------------------------------------
# Lance ça en premier pour confirmer les noms de dossiers exacts
# (parfois "REAL"/"FAKE", parfois "real"/"fake" selon la version)
print("Structure de data_cifake/ :")
for root, dirs, files in os.walk("data_cifake"):
    level = root.replace("data_cifake", "").count(os.sep)
    indent = "  " * level
    print(f"{indent}{os.path.basename(root)}/ ({len(files)} fichiers)")
    if level > 2:
        dirs.clear()  # n'affiche pas plus profond que 2 niveaux

# ------------------------------------------------------------------
# ÉTAPE 2 — Construire un CSV pour CIFAKE (même format que train.csv)
# ------------------------------------------------------------------
# ADAPTE ces 2 chemins si l'étape 1 montre une structure différente
CIFAKE_REAL_DIR = "data_cifake/train/REAL"
CIFAKE_FAKE_DIR = "data_cifake/train/FAKE"

real_files = glob.glob(os.path.join(CIFAKE_REAL_DIR, "*"))
fake_files = glob.glob(os.path.join(CIFAKE_FAKE_DIR, "*"))
print(f"\nCIFAKE : {len(real_files)} réelles, {len(fake_files)} fake")

# On limite à ~5000 de chaque pour ne pas déséquilibrer ton dataset actuel
# (qui a ~40000 par classe) et pour rester raisonnable en temps de calcul
N_SAMPLES = 5000
import random
random.seed(42)
real_sample = random.sample(real_files, min(N_SAMPLES, len(real_files)))
fake_sample = random.sample(fake_files, min(N_SAMPLES, len(fake_files)))

cifake_rows = (
    [{"file_name": f, "label": 0} for f in real_sample] +
    [{"file_name": f, "label": 1} for f in fake_sample]
)
cifake_df = pd.DataFrame(cifake_rows)
print(f"CIFAKE échantillonné : {len(cifake_df)} images")

# ------------------------------------------------------------------
# ÉTAPE 2bis — Ajouter DALL-E 3 (pas de vraies images fournies avec ce
# dataset, donc label=1 uniquement — les vraies images viennent déjà
# de ton dataset original + CIFAKE)
# ------------------------------------------------------------------
DALLE_DIR = "data_dalle3"
dalle_files = glob.glob(os.path.join(DALLE_DIR, "*"))
print(f"DALL-E 3 trouvées : {len(dalle_files)}")

dalle_df = pd.DataFrame(
    [{"file_name": f, "label": 1} for f in dalle_files]
)

# ------------------------------------------------------------------
# ÉTAPE 3 — Combiner avec ton dataset actuel
# ------------------------------------------------------------------
# Important : les chemins de ton dataset actuel sont relatifs à "data/"
# (ex: "train_data/xxx.jpg"), alors que ceux de CIFAKE sont déjà des
# chemins complets ("data_cifake/train/REAL/xxx.jpg"). On uniformise
# en chemins ABSOLUS pour les deux, pour éviter toute confusion.

original_df = pd.read_csv("data/train.csv")
original_df["file_name"] = original_df["file_name"].apply(
    lambda x: os.path.join("data", x)
)
original_df = original_df[["file_name", "label"]]

combined_df = pd.concat([original_df, cifake_df, dalle_df], ignore_index=True)
combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)  # mélange

print(f"\nDataset combiné : {len(combined_df)} images")
print(combined_df["label"].value_counts())

combined_df.to_csv("combined_train.csv", index=False)
print("Sauvegardé dans combined_train.csv")