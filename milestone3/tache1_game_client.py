from __future__ import annotations
import logging
import sys
import time
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import requests
from tache3_tidydata import game_dict_to_df  # noqa: E402  (étape 1, tâche 3)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  
    sys.path.insert(0, str(ROOT))


logger = logging.getLogger(__name__)

BASE_URL = "https://api-web.nhle.com/v1"

#Ligne des buts
NET_X = 89.0  

#Noms des colonnes vus à l'entraînement 
MODEL_INPUTS = ["distance", "angle"]

#Colonnes de sortie du client de jeu (tirs déjà traités)
OUTPUT_COLUMNS = [
    "game_id", "event_id", "period", "time_in_period", "team", "is_home", "x", "y",
    "distance", "angle", "is_goal", "empty_net",
]


def _empty_batch() -> pd.DataFrame:
    """Renvoie un DataFrame vide avec les colonnes de sortie du client de jeu."""
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def _text(value: object) -> object:
    """Les noms de l'API sont souvent de la forme {"default": "..."}.
    Renvoie la valeur par défaut si c'est un dictionnaire, sinon la valeur elle-même."""

    return value.get("default") if isinstance(value, dict) else value


def _team_info(team: dict) -> dict:
    """Renvoie un dictionnaire avec les infos de l'équipe : id, abréviation, nom et score."""

    words = [str(_text(team.get(key))) for key in ("placeName", "commonName") if _text(team.get(key))]
    name = " ".join(words) or _text(team.get("name")) or team.get("abbrev", "?")
    return {
        "id": team.get("id"),
        "abbrev": team.get("abbrev"),
        "name": str(name), 
        "score": int(team.get("score") or 0),
    }


def extract_game_info(game: dict) -> dict:
    """Renvoie les informations du match sous forme de dictionnaire: équipes, score, période, temps restant."""

    period = game.get("periodDescriptor") or {}
    clock = game.get("clock") or {}
    return {
        "game_id": game.get("id"),
        "state": game.get("gameState"),
        "period": period.get("number"),
        "period_type": period.get("periodType"), 
        "time_remaining": clock.get("timeRemaining"), 
        "in_intermission": bool(clock.get("inIntermission", False)),
        "home": _team_info(game.get("homeTeam") or {}),
        "away": _team_info(game.get("awayTeam") or {}),
    }


def _zone_codes(game: dict) -> dict:
    """Renvoie un dictionnaire avec les codes de zone pour chaque eventId (O, D ou N : zone de l'équipe qui tire)."""

    return {
        play.get("eventId"): (play.get("details") or {}).get("zoneCode")
        for play in game.get("plays", [])
    }

#Fonction concue avec l'aide de Claude (Opus 5.5)
def _attack_direction(new: pd.DataFrame, context: pd.DataFrame, zone_codes: dict) -> pd.Series:
    """+1 si l'équipe qui tire attaque vers x > 0, -1 vers x < 0, NaN si inconnu. 
    La fonction essaie trois solutions pour déterminer le sens d'attaque (chaque essaie est appliqué seulement aux tirs pour lesquels le sens d'attaque est encore inconnu) :
    1. Si la zone de tir est connue (O ou D), on utilise le signe de x pour déterminer le sens d'attaque.
    2. Si la zone de tir est inconnue, on utilise le côté défensif de l'équipe à domicile (home_defending_side) pour déterminer le sens d'attaque.
    3. Si le sens d'attaque est encore inconnu, on utilise la médiane des x pour chaque période et équipe dans le contexte (tous les tirs du match) pour déterminer le sens d'attaque.

    La fonction renvoie une série avec le sens d'attaque pour chaque tir dans "new", avec l'index correspondant à "new".
    """

    x = pd.to_numeric(new["x"], errors="coerce")
    nonzero = x.notna() & x.ne(0)
    zone = new["event_id"].map(lambda event_id: str(zone_codes.get(event_id) or "").upper())

    #Utilisation de la zone de tir pour déterminer le sens d'attaque
    direction = pd.Series(np.nan, index=new.index, dtype=float)
    offensive, defensive = nonzero & zone.eq("O"), nonzero & zone.eq("D")
    direction.loc[offensive] = np.sign(x[offensive])
    direction.loc[defensive] = -np.sign(x[defensive])

    #Si la zone est inconnue, on utilise le côté défensif de l'équipe à domicile (home_defending_side) pour déterminer le sens d'attaque
    sides = {"left": 1.0, "right": -1.0}
    side = new["home_defending_side"].map(lambda value: sides.get(str(value).strip().lower(), np.nan))
    side = side.astype(float).where(new["is_home"].astype(bool), -side.astype(float))
    direction = direction.fillna(side)

    #Si le sens d'attaque est encore inconnu, on utilise la médiane des x pour chaque période et équipe
    context_x = pd.to_numeric(context["x"], errors="coerce")
    medians = context_x.groupby([context["period"], context["team"]]).median().to_dict()
    from_median = pd.Series(
        [np.sign(medians.get(key, np.nan)) for key in zip(new["period"], new["team"])],
        index=new.index,
        dtype=float,
    ).replace(0.0, np.nan)
    return direction.fillna(from_median)


def compute_features(new: pd.DataFrame, context: pd.DataFrame, zone_codes: dict) -> pd.DataFrame:
    """Caractéristiques de base des tirs "new" (lignes produites par "game_dict_to_df").

    Mêmes formules que "add_features" du fichier milestone2/Jalon2_tache2_features.py, qui a
    produit les données d'entraînement des régressions logistiques. Seul le sens
    d'attaque est trouvé tir par tir (voir la fonction _attack_direction).

    La fonction renvoie un DataFrame avec les colonnes suivantes : game_id, event_id, period, time_in_period, team,
    is_home, x, y, distance, angle, is_goal, empty_net. Les colonnes distance et angle sont calculées à partir 
    des coordonnées x et y et du sens d'attaque. Si les coordonnées sont manquantes ou si le sens d'attaque est inconnu, distance et angle seront NaN.
    """

    x = pd.to_numeric(new["x"], errors="coerce")
    y = pd.to_numeric(new["y"], errors="coerce")

    # Distance, dans le sens de la longueur de la patinoire, entre le tir et la ligne des buts.
    ahead = NET_X - _attack_direction(new, context, zone_codes) * x  

    return pd.DataFrame(
        {
            "game_id": new["game_id"].astype(int),
            "event_id": new["event_id"].astype(int),
            "period": new["period"].astype(int),
            "time_in_period": new["time_in_period"],
            "team": new["team"],
            "is_home": new["is_home"].astype(bool),
            "x": x,
            "y": y,
            "distance": np.hypot(ahead, y),
            "angle": np.degrees(np.arctan2(y.abs(), ahead)), 
            "is_goal": new["is_goal"].astype(int),
            "empty_net": new["empty_net"].eq(True).astype(int),  
        },
        index=new.index,
    )


class GameClient:
    """Client de jeu en direct : un ping = une requête, puis seulement les tirs pas encore traités."""

    #Initialisation du client de jeu avec l'URL de base de l'API, le délai d'attente et la session HTTP.
    def __init__(self, base_url: str = BASE_URL, timeout: float = 10.0, session=None):
        self.base_url = base_url
        self.timeout = timeout
        self.session = session or requests.Session()
        self.last_error: Optional[str] = None
        self.reset()

    def reset(self) -> None:
        """Oublie le match en cours : tracker, tirs traités et infos du match."""

        self.game_id: Optional[int] = None
        self.seen: set[int] = set()
        self.events = _empty_batch()
        self.game_info: dict = {}

    def fetch_game(self, game_id: int) -> dict:
        """Play-by-play complet du match (JSON de l'API de la LNH)."""

        url = f"{self.base_url}/gamecenter/{game_id}/play-by-play"
        logger.debug("GET %s", url)
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()

        return response.json()

    def ping_game(self, game_id) -> pd.DataFrame:
        """Interroge l'API et renvoie les tirs du match qui n'ont pas encore été traités.

        - Le 1er ping d'un match renvoie tous les tirs déjà joués ; les pings suivants envoient
          seulement les nouveaux. Changer de "game_id" remet le tracker à zéro.
        - Les tirs renvoyés sont ajoutés au tracker et ne seront plus renvoyés.
        - Un tir sans coordonnées a "distance" et "angle" à NaN ; il faut l'écarter
          avant de faire predict_proba.
        - Si la requête échoue, l'erreur va dans les logs et dans "last_error", le lot
          renvoyé est vide et le tracker ne change pas.
        - Tous les tirs traités du match restent dans "self.events".
        """

        self.last_error = None

        # Vérifie que l'identifiant du match est un entier valide
        try:
            game_id = int(str(game_id).strip())
        except ValueError:
            return self._fail(f"Identifiant de match invalide : {game_id!r}")

        # Récupère le match depuis l'API 
        try:
            game = self.fetch_game(game_id)
        except (requests.RequestException, ValueError) as error:
            return self._fail(f"Impossible de récupérer le match {game_id} : {error}")

        # Si le match a changé, on réinitialise le tracker et on met à jour l'identifiant du match
        if game_id != self.game_id:  
            if self.game_id is not None:
                logger.info("Changement de match (%s -> %s) : tracker remis à zéro", self.game_id, game_id)
            self.reset()
            self.game_id = game_id
        self.game_info = extract_game_info(game)

        # Transforme le dictionnaire du match en DataFrame de tirs
        try:
            shots = game_dict_to_df(game)
        except (KeyError, TypeError, ValueError) as error:
            return self._fail(f"Réponse inattendue de l'API pour le match {game_id} : {error!r}", exc_info=True)
        if shots.empty:
            logger.info("Match %s (%s) : aucun tir pour l'instant", game_id, self.game_info["state"])
            return _empty_batch()
        shots = shots.drop_duplicates("event_id", keep="last")
        self._forget_vanished(set(shots["event_id"].astype(int)))

        # On ne garde que les tirs qui n'ont pas encore été traités
        new = shots[~shots["event_id"].astype(int).isin(self.seen)]
        if new.empty:
            logger.info("Match %s : aucun nouveau tir (%d déjà traités)", game_id, len(self.seen))
            return _empty_batch()

        # On calcule les caractéristiques des tirs nouveaux et on met à jour le tracker
        df = compute_features(new, shots, _zone_codes(game)).reset_index(drop=True)
        missing = df[MODEL_INPUTS].isna().any(axis=1)
        if missing.any():
            logger.warning(
                "Match %s : %d tir(s) sans coordonnées ou sans sens d'attaque (événements %s) : "
                "distance/angle = NaN",
                game_id, int(missing.sum()), df.loc[missing, "event_id"].tolist(),
            )
        self.seen.update(int(event_id) for event_id in df["event_id"])
        self.events = df.copy() if self.events.empty else pd.concat([self.events, df], ignore_index=True)
        logger.info("Match %s : %d nouveau(x) tir(s), %d au total", game_id, len(df), len(self.seen))
        
        return df

    def _forget_vanished(self, current_ids: set[int]) -> None:
        """Retire les tirs traités qui ne sont plus dans le flux """

        vanished = self.seen - current_ids
        if not vanished:
            return
        logger.warning(
            "Match %s : %d tir(s) déjà traité(s) ne sont plus dans le flux et sont retirés : %s",
            self.game_id, len(vanished), sorted(vanished),
        )
        self.seen -= vanished
        self.events = self.events[~self.events["event_id"].isin(vanished)].reset_index(drop=True)

    def _fail(self, message: str, exc_info: bool = False) -> pd.DataFrame:
        """Enregistre une erreur et renvoie un DataFrame vide."""

        self.last_error = message
        logger.error(message, exc_info=exc_info)
        return _empty_batch()


def main(argv: Optional[list[str]] = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Interroge un match de la LNH avec le client de jeu (sans modèle).")
    parser.add_argument("game_id", help="identifiant du match, p. ex. 2022030411")
    parser.add_argument("--pings", type=int, default=2, help="nombre de pings (2 par défaut)")
    parser.add_argument("--interval", type=float, default=0.0, help="secondes entre deux pings")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")

    client = GameClient()
    for number in range(1, args.pings + 1):
        if number > 1:
            time.sleep(args.interval)
        df = client.ping_game(args.game_id)
        print(f"\nPing {number} : {len(df)} nouveau(x) tir(s)")
        if not df.empty:
            print(df.to_string(max_rows=20))
    print("\nMatch :", client.game_info)


if __name__ == "__main__":
    main()
