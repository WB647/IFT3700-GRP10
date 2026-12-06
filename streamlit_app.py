"""Tableau de bord du jalon 3. Interface développée avec l'aide de ChatGPT."""
import logging
from threading import Lock

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from milestone3 import tache2A_model_loader as loader
from milestone3.tache1_game_client import GameClient


@st.cache_resource
def model_lock():
    # Le chargeur de la tâche 2A partage son modèle entre les sessions.
    return Lock()


def update_game(client, game_id, previous):
    """Conserve les prédictions par événement et ne prédit que les nouveaux tirs."""
    client.ping_game(game_id)
    if client.last_error:
        raise ValueError(client.last_error)

    shots = client.events.copy()
    scores = previous.reindex(shots["event_id"])
    with model_lock():
        features = list(loader.current_model.feature_names_in_)
        valid = shots[features].notna().all(axis=1)
        pending = valid & ~shots["event_id"].isin(scores["xG"].dropna().index)
        if pending.any():
            ids = shots.loc[pending, "event_id"]
            scores.loc[ids, "xG"] = loader.predict(shots.loc[pending, features])
            scores.loc[ids, "Modèle"] = loader.current_name

    return scores, shots.join(scores, on="event_id")


def main():
    st.set_page_config(page_title="Buts espérés | LNH", layout="wide")
    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    st.title("Buts espérés · LNH")

    with st.sidebar:
        st.header("Modèle W&B")
        with st.form("model"):
            workspace = st.text_input(
                "Espace de travail", "IFT3700-2026-10/ift3700-milestone-2"
            )
            name = st.text_input("Modèle", "logreg_distance_angle")
            version = st.text_input("Version", "latest")
            load = st.form_submit_button("Télécharger le modèle")

        with model_lock():
            if load and not loader.download_registry_model(
                workspace.strip(), name.strip(), version.strip()
            ):
                st.error("Chargement impossible. Vérifiez le modèle, la version et l’accès W&B.")
            active = loader.current_name
        st.write("Modèle actif", active or "Aucun")

    with st.form("game"):
        game_id = st.text_input("Identifiant du match", "2021020329").strip()
        ping = st.form_submit_button("Requête jeu", disabled=active is None)

    if active is None:
        st.info("Chargez un modèle pour interroger le match.")

    state = st.session_state
    if "client" not in state:
        state.client = GameClient()

    if ping:
        if len(game_id) != 10 or not game_id.isascii() or not game_id.isdigit():
            st.error("Entrez un identifiant de match à 10 chiffres.")
        else:
            scores = pd.DataFrame(
                {"xG": pd.Series(dtype=float), "Modèle": pd.Series(dtype=object)}
            )
            if state.get("display_id") == game_id:
                scores = state.scores

            try:
                scores, shots = update_game(state.client, game_id, scores)
            except Exception as error:
                logging.exception("Échec de la mise à jour du match %s", game_id)
                st.error(f"Mise à jour impossible : {error}")
            else:
                state.update(
                    display_id=game_id,
                    scores=scores,
                    shots=shots,
                    info=state.client.game_info,
                )

    if "info" in state:
        info, shots = state.info, state.shots
        st.subheader(f"{info['away']['name']} @ {info['home']['name']}")
        st.write(
            f"Match {state.display_id} · Période {info['period'] or '—'} · "
            f"Temps restant : {info['time_remaining'] or '—'}"
        )

        for column, side in zip(st.columns(2), ("away", "home")):
            team = info[side]
            xg = shots.loc[shots["is_home"].eq(side == "home"), "xG"].sum()
            with column:
                st.metric(f"{team['name']} · buts", team["score"])
                st.metric(
                    "Buts espérés (xG)",
                    f"{xg:.2f}",
                    delta=f"{xg - team['score']:+.2f} (xG − buts)",
                )

        st.subheader("Tirs du match")
        missing = int(shots["xG"].isna().sum())
        if missing:
            st.caption(f"{missing} tir(s) sans caractéristiques suffisantes, exclus des totaux xG.")
        st.dataframe(shots, hide_index=True)


if __name__ == "__main__":
    main()