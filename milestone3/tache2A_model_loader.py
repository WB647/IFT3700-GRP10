import glob
import logging
import os

import joblib

logger = logging.getLogger(__name__)

CACHE_DIR = "data/registry_models"

# modèle actuellement chargé (None au départ)
current_model = None
current_name = None


def _load_from_folder(folder):
    """Charge le premier fichier .joblib trouvé dans le dossier."""
    files = glob.glob(os.path.join(folder, "*.joblib"))
    if not files:
        raise FileNotFoundError(f"aucun fichier .joblib dans {folder}")
    return joblib.load(files[0])


def download_registry_model(workspace, model, version):
    """Télécharge (ou recharge) un modèle du registre Wandb.
    Retourne True si le modèle a changé, False sinon (l'ancien est gardé)."""
    global current_model, current_name

    name = f"{workspace}/{model}:{version}"
    folder = os.path.join(CACHE_DIR, f"{workspace}_{model}_{version}".replace("/", "_"))

    try:
        if os.path.isdir(folder) and glob.glob(os.path.join(folder, "*.joblib")):
            logger.info("Modèle %s déjà téléchargé, chargement local", name)
        else:
            logger.info("Téléchargement du modèle %s depuis Wandb", name)
            import wandb
            api = wandb.Api()
            artifact = api.artifact(name)
            artifact.download(root=folder)

        new_model = _load_from_folder(folder)
    except Exception as e:
        logger.error("Échec du chargement de %s : %s. Le modèle actuel (%s) est conservé",
                     name, e, current_name)
        return False

    current_model = new_model
    current_name = name
    logger.info("Le modèle change : %s est maintenant chargé", name)
    return True


def predict(X):
    """Retourne la probabilité de but pour chaque ligne de X (DataFrame de features)."""
    if current_model is None:
        logger.error("predict appelé sans modèle chargé")
        raise RuntimeError("Aucun modèle chargé : appeler download_registry_model d'abord")

    logger.info("Prédiction sur %d tirs avec %s", len(X), current_name)
    return current_model.predict_proba(X)[:, 1]