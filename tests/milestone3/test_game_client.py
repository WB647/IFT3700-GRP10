"""Tests du client de jeu (étape 3, tâche 1).

L'API de la LNH n'est jamais appelée : une fausse session renvoie des « états »
successifs d'un même match, comme pendant un match en direct.
Lancer depuis la racine du dépôt : python -m pytest tests/milestone3 -q
"""

import copy
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from milestone3.tache1_game_client import MODEL_INPUTS, OUTPUT_COLUMNS, GameClient
from tache3_tidydata import game_dict_to_df

ROOT = Path(__file__).resolve().parents[2]
GAME_ID = 2025020100
HOME, AWAY = 1, 2  # MTL à domicile, TOR en visite


# ---------------------------------------------------------------- données factices

def play(event_id, kind, period=1, x=None, y=None, owner=HOME, side="left",
         situation="1551", zone="O", period_type="REG", time="05:00"):
    details = {"eventOwnerTeamId": owner, "xCoord": x, "yCoord": y, "zoneCode": zone,
               "shotType": "wrist", "shootingPlayerId": 11, "goalieInNetId": 22}
    if x is None:
        del details["xCoord"], details["yCoord"]
    if zone is None:
        del details["zoneCode"]
    event = {"eventId": event_id, "typeDescKey": kind, "timeInPeriod": time,
             "periodDescriptor": {"number": period, "periodType": period_type},
             "situationCode": situation, "homeTeamDefendingSide": side, "details": details}
    if side is None:
        del event["homeTeamDefendingSide"]
    if situation is None:
        del event["situationCode"]
    return event


def make_game(plays, game_id=GAME_ID):
    return {
        "id": game_id, "season": 20252026, "gameType": 2, "gameState": "LIVE",
        "periodDescriptor": {"number": 2, "periodType": "REG"},
        "clock": {"timeRemaining": "12:34", "secondsRemaining": 754, "running": True, "inIntermission": False},
        "homeTeam": {"id": HOME, "abbrev": "MTL", "placeName": {"default": "Montréal"},
                     "commonName": {"default": "Canadiens"}, "score": 1},
        "awayTeam": {"id": AWAY, "abbrev": "TOR", "placeName": {"default": "Toronto"},
                     "commonName": {"default": "Maple Leafs"}, "score": 1},
        "rosterSpots": [],
        "plays": plays,
    }


# 1re période : MTL défend la gauche, donc attaque vers x > 0 ; TOR attaque vers x < 0.
# 2e période : les équipes changent de côté.
PLAYS = [
    play(1, "faceoff", x=0, y=0),
    play(2, "shot-on-goal", x=79, y=0),                           # MTL : 10 pi, 0°
    play(3, "shot-on-goal", x=-69, y=20, owner=AWAY),             # TOR : 20 pi devant, 20 pi de côté
    play(4, "hit", x=50, y=5),
    play(5, "goal", x=85, y=-3),                                  # MTL : 4 pi devant, 3 de côté -> 5 pi
    play(6, "missed-shot", x=-60, y=0, owner=AWAY),               # pas un tir au but : ignoré
    play(7, "shot-on-goal", period=2, x=-60, y=10, side="right"),
    play(8, "shot-on-goal", period=2, x=70, y=-5, owner=AWAY, side="right"),
    play(9, "goal", period=2, x=50, y=0, owner=AWAY, side="right", situation="1560"),  # filet de MTL désert
    play(10, "goal", period=5, x=80, y=0, period_type="SO"),      # tir de barrage : ignoré
]
SHOT_IDS = [2, 3, 5, 7, 8, 9]


def snapshot(n, plays=PLAYS, game_id=GAME_ID):
    """État du match quand seuls les n premiers événements ont eu lieu."""
    return make_game(copy.deepcopy(plays[:n]), game_id)


class FakeResponse:
    def __init__(self, payload=None, status=200):
        self.payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")

    def json(self):
        return copy.deepcopy(self.payload)


class FakeSession:
    """Renvoie les réponses dans l'ordre ; la dernière est répétée (le match n'avance plus)."""

    def __init__(self, *responses):
        self.responses, self.urls = list(responses), []

    def get(self, url, timeout=None):
        self.urls.append(url)
        response = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(response, Exception):
            raise response
        if isinstance(response, int):
            return FakeResponse(status=response)
        return FakeResponse(response)


def client_for(*responses):
    return GameClient(session=FakeSession(*responses))


# ---------------------------------------------------------------- requête et filtrage

def test_ping_requests_the_play_by_play_of_the_game():
    client = client_for(snapshot(len(PLAYS)))
    client.ping_game(str(GAME_ID))  # un identifiant saisi dans Streamlit est une chaîne
    assert client.session.urls == [f"https://api-web.nhle.com/v1/gamecenter/{GAME_ID}/play-by-play"]


def test_first_ping_returns_every_shot_and_goal_only():
    batch = client_for(snapshot(len(PLAYS))).ping_game(GAME_ID)
    assert list(batch.columns) == OUTPUT_COLUMNS
    assert batch["event_id"].tolist() == SHOT_IDS  # ni mise en jeu, ni tir raté, ni tir de barrage
    assert batch["is_goal"].tolist() == [0, 0, 1, 0, 0, 1]


def test_later_pings_return_only_new_shots():
    client = client_for(snapshot(4), snapshot(7), snapshot(len(PLAYS)))
    batches = [client.ping_game(GAME_ID) for _ in range(4)]
    assert [b["event_id"].tolist() for b in batches] == [[2, 3], [5, 7], [8, 9], []]
    assert client.events["event_id"].tolist() == SHOT_IDS
    assert not client.events["event_id"].duplicated().any()
    assert client.seen == set(SHOT_IDS)


def test_live_batches_equal_processing_the_finished_game_at_once():
    live = client_for(snapshot(4), snapshot(7), snapshot(len(PLAYS)))
    for _ in range(3):
        live.ping_game(GAME_ID)
    at_once = client_for(snapshot(len(PLAYS))).ping_game(GAME_ID)
    pd.testing.assert_frame_equal(live.events, at_once)


def test_game_not_started_returns_empty_batch():
    client = client_for(make_game([]))
    batch = client.ping_game(GAME_ID)
    assert batch.empty and list(batch.columns) == OUTPUT_COLUMNS
    assert client.last_error is None


def test_new_game_id_resets_the_tracker():
    other = 2025020101
    client = client_for(snapshot(len(PLAYS)), snapshot(len(PLAYS), game_id=other))
    client.ping_game(GAME_ID)
    batch = client.ping_game(other)
    assert batch["event_id"].tolist() == SHOT_IDS  # mêmes eventId, mais autre match
    assert client.game_id == other
    assert client.events["game_id"].eq(other).all()


def test_vanished_shot_is_removed(caplog):
    without_goal = [p for p in PLAYS if p["eventId"] != 5]  # but annulé après révision
    client = client_for(snapshot(len(PLAYS)), make_game(copy.deepcopy(without_goal)))
    client.ping_game(GAME_ID)
    with caplog.at_level(logging.WARNING):
        assert client.ping_game(GAME_ID).empty
    assert 5 not in client.seen and 5 not in client.events["event_id"].tolist()
    assert "ne sont plus dans le flux" in caplog.text


# ---------------------------------------------------------------- caractéristiques

def test_distance_and_angle_follow_the_attack_direction_of_each_period():
    batch = client_for(snapshot(len(PLAYS))).ping_game(GAME_ID).set_index("event_id")
    expected = {  # event_id: (pieds devant la ligne des buts, écart latéral)
        2: (10, 0), 3: (20, 20), 5: (4, 3), 7: (29, 10), 8: (19, 5), 9: (39, 0),
    }
    for event_id, (ahead, side) in expected.items():
        assert batch.loc[event_id, "distance"] == pytest.approx(np.hypot(ahead, side))
        assert batch.loc[event_id, "angle"] == pytest.approx(np.degrees(np.arctan2(side, ahead)))


def test_empty_net_comes_from_situation_code_and_team():
    plays = [
        play(1, "goal", x=50, y=0, owner=AWAY, situation="1560"),  # gardien de MTL retiré, TOR marque
        play(2, "shot-on-goal", x=80, y=0, owner=HOME, situation="1560"),  # gardien de TOR présent
        play(3, "goal", x=80, y=0, owner=HOME, situation="0651"),  # gardien de TOR retiré, MTL marque
        play(4, "shot-on-goal", x=80, y=0, owner=HOME, situation=None),  # inconnu -> 0
    ]
    batch = client_for(make_game(plays)).ping_game(GAME_ID)
    assert batch["empty_net"].tolist() == [1, 0, 1, 0]


def test_zone_code_wins_over_a_wrong_defending_side():
    plays = [play(1, "shot-on-goal", x=80, y=0, side="right", zone="O")]  # le côté contredit la zone
    batch = client_for(make_game(plays)).ping_game(GAME_ID)
    assert batch.loc[0, "distance"] == pytest.approx(9)


def test_defending_side_is_used_for_neutral_zone_shots():
    plays = [play(1, "shot-on-goal", x=10, y=0, owner=AWAY, side="left", zone="N")]  # TOR attaque à gauche
    batch = client_for(make_game(plays)).ping_game(GAME_ID)
    assert batch.loc[0, "distance"] == pytest.approx(99)


def test_median_fallback_uses_every_shot_received_not_only_the_new_ones():
    plays = [
        play(1, "shot-on-goal", period=3, x=70, y=0, side=None),
        play(2, "shot-on-goal", period=3, x=75, y=0, side=None),
        # sans zone ni côté : un lot d'un seul tir donnerait le mauvais sens (x < 0)
        play(3, "shot-on-goal", period=3, x=-20, y=0, side=None, zone=None),
    ]
    client = client_for(make_game(copy.deepcopy(plays[:2])), make_game(copy.deepcopy(plays)))
    client.ping_game(GAME_ID)
    batch = client.ping_game(GAME_ID)
    assert batch.loc[0, "distance"] == pytest.approx(109)  # 89 + 20 : tir pris de sa propre zone


def test_features_match_the_training_pipeline_of_milestone_2():
    pytest.importorskip("matplotlib")
    from milestone2.Jalon2_tache2_features import add_features

    game = snapshot(len(PLAYS))
    training = add_features(game_dict_to_df(game)).set_index("event_id")
    batch = client_for(game).ping_game(GAME_ID).set_index("event_id")
    for column in ("distance", "angle", "is_goal", "empty_net"):
        np.testing.assert_allclose(batch[column], training.loc[batch.index, column].astype(float))


def test_shot_without_coordinates_has_nan_features_and_is_tracked(caplog):
    plays = [play(1, "shot-on-goal", x=80, y=0), play(2, "shot-on-goal")]  # 2 : pas de coordonnées
    client = client_for(make_game(plays))
    with caplog.at_level(logging.WARNING):
        batch = client.ping_game(GAME_ID)
    assert batch.loc[1, MODEL_INPUTS].isna().all()
    assert client.seen == {1, 2}
    assert "sans coordonnées" in caplog.text


# ---------------------------------------------------------------- compatibilité avec le modèle

def test_batch_works_with_a_sklearn_model_through_the_task_2a_loader(monkeypatch):
    linear_model = pytest.importorskip("sklearn.linear_model")
    pytest.importorskip("joblib")
    import milestone3.tache2A_model_loader as model_loader

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"distance": rng.uniform(0, 90, 200), "angle": rng.uniform(0, 90, 200)})
    model = linear_model.LogisticRegression().fit(X, (X["distance"] < 20).astype(int))
    monkeypatch.setattr(model_loader, "current_model", model)
    monkeypatch.setattr(model_loader, "current_name", "test/logreg_distance_angle:v0")

    batch = client_for(snapshot(len(PLAYS))).ping_game(GAME_ID)
    proba = pd.Series(model_loader.predict(batch[["distance", "angle"]]), index=batch["event_id"])
    assert proba.between(0, 1).all()
    assert proba[5] > proba[9]  # tir à 5 pi plus dangereux qu'un tir à 39 pi


# ---------------------------------------------------------------- erreurs et infos du match

@pytest.mark.parametrize("failure", [404, requests.ConnectionError("pas de réseau"), requests.Timeout("trop long")])
def test_request_failure_does_not_crash_and_keeps_previous_state(failure):
    client = client_for(snapshot(4), failure)
    client.ping_game(GAME_ID)
    batch = client.ping_game(GAME_ID)
    assert batch.empty
    assert "Impossible de récupérer le match" in client.last_error
    assert client.events["event_id"].tolist() == [2, 3] and client.game_id == GAME_ID


def test_invalid_game_id_does_not_call_the_api():
    client = client_for(snapshot(4))
    assert client.ping_game("abc").empty
    assert "invalide" in client.last_error and client.session.urls == []


def test_game_info_for_the_dashboard():
    client = client_for(snapshot(len(PLAYS)))
    client.ping_game(GAME_ID)
    info = client.game_info
    assert info["home"] == {"id": HOME, "abbrev": "MTL", "name": "Montréal Canadiens", "score": 1}
    assert info["away"]["name"] == "Toronto Maple Leafs"
    assert (info["period"], info["time_remaining"], info["state"]) == (2, "12:34", "LIVE")


# ---------------------------------------------------------------- vrai match (si téléchargé)

REAL_GAME = ROOT / "data" / "raw" / "20222023" / "2022030411.json"


@pytest.mark.skipif(not REAL_GAME.exists(), reason="data/raw/20222023/2022030411.json absent")
def test_replay_of_a_real_game_returns_each_shot_once():
    import json

    game = json.loads(REAL_GAME.read_text(encoding="utf-8"))
    states = [dict(game, plays=game["plays"][:n]) for n in range(25, len(game["plays"]) + 25, 25)]
    client = client_for(*states)
    returned = [event_id for _ in states for event_id in client.ping_game(game["id"])["event_id"]]

    assert sorted(returned) == sorted(set(game_dict_to_df(game)["event_id"]))  # chaque tir une seule fois
    assert client.events["distance"].notna().mean() > 0.95