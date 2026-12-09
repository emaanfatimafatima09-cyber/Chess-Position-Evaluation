import streamlit as st
import numpy as np
import joblib
import chess
from huggingface_hub import hf_hub_download

# Page configuration must be the first Streamlit command.
st.set_page_config(
    page_title="Chess Position Evaluation",
    page_icon="♟️",
    layout="wide"
)

CLASS_NAMES = ["Black Winning", "Balanced", "White Winning"]
EXPECTED_FEATURES = 834

# ---------------- MODEL LOADING ----------------
@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="Emanyyyy/chess-extra-trees-model",
        filename="chess_extra_trees_model.joblib"
    )
    model = joblib.load(model_path)

    if getattr(model, "n_features_in_", None) != EXPECTED_FEATURES:
        raise ValueError(
            f"Model expects {getattr(model, 'n_features_in_', 'unknown')} "
            f"features, but this app is configured for {EXPECTED_FEATURES}."
        )
    return model


# ---------------- FEATURE EXTRACTION ----------------
PIECES = "PNBRQKpnbrqk"

def extract_features(fen):
    try:
        board_obj = chess.Board(fen)
    except Exception as error:
        raise ValueError(f"Invalid FEN position: {error}")

    parts = fen.split()
    rows = parts[0].split("/")
    board = []

    for row in rows:
        current_row = []
        for char in row:
            if char.isdigit():
                current_row.extend(["."] * int(char))
            else:
                current_row.append(char)
        board.append(current_row)

    if len(board) != 8 or any(len(row) != 8 for row in board):
        raise ValueError("Invalid FEN board: it must contain 8 ranks of 8 squares.")

    features = []

    # 1. One-hot board encoding: 12 pieces x 64 squares = 768 features
    for piece in PIECES:
        for r in range(8):
            for c in range(8):
                features.append(int(board[r][c] == piece))

    # 2. Piece counts
    counts = {
        piece: sum(row.count(piece) for row in board)
        for piece in PIECES
    }
    for piece in PIECES:
        features.append(counts[piece])

    # 3. Material balance
    white_material = (
        counts["P"] + 3 * counts["N"] + 3 * counts["B"]
        + 5 * counts["R"] + 9 * counts["Q"]
    )
    black_material = (
        counts["p"] + 3 * counts["n"] + 3 * counts["b"]
        + 5 * counts["r"] + 9 * counts["q"]
    )
    features.extend([
        white_material,
        black_material,
        white_material - black_material,
        white_material + black_material
    ])

    # 4. Pawn structure
    white_pawns = [
        (r, c) for r in range(8) for c in range(8)
        if board[r][c] == "P"
    ]
    black_pawns = [
