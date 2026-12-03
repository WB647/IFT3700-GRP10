import logging

import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # lit WANDB_API_KEY et WANDB_ENTITY dans le fichier .env

import tache2A_model_loader as model_loader

logging.basicConfig(level=logging.INFO)

WORKSPACE = "IFT3700-2026-10/ift3700-milestone-2"  # équipe/projet où se trouvent nos modèles

# quelques tirs de l'étape 2 pour tester
shots = pd.read_csv("data/etape2_shots_train.csv").dropna(subset=["distance", "angle"]).head(5)

print(model_loader.download_registry_model(WORKSPACE, "logreg_distance", "latest"))  # True
print(model_loader.predict(shots[["distance"]]))

print(model_loader.download_registry_model(WORKSPACE, "logreg_distance_angle", "latest"))  # True (échange sans redémarrer)
print(model_loader.predict(shots[["distance", "angle"]]))

print(model_loader.download_registry_model(WORKSPACE, "modele_inexistant", "latest"))  # False, l'ancien modèle est gardé
print(model_loader.predict(shots[["distance", "angle"]]))  # marche encore avec logreg_distance_angle