"""
Preprocessing.py: Preprocesses df from downloadShots.py for featureSelection.py.

- Run after downloadShots.py and downloadKeyPasses.py

Feature Engineering:
- Adds location-based features angle and distance
- Adds player shot info, prior_shots_in_match and has_scored_in_match
- Condenses position into new player_role attribute
- Adds assist_type from each shot's key pass (needs downloadKeyPasses.py to be run first)
- Adds is_goal binary attribute to serve as output for training

Data Cleaning:
- Fills NaN values of binary and categorical attributes
- Drops penalty kicks
- Drops attributes related to other event types (not used by type=Shot)
- Drops attributes that are unlikely to be used going forward

Saves result as preprocessed_shots_df.pkl
"""

# import statements
import pandas as pd
import numpy as np
import os
import warnings

# connects to statsbombpy
from statsbombpy import sb

# suppresses error message for lack of credentials
warnings.filterwarnings("ignore", message = "credentials were not supplied")


# removes limit on number of columns in dataframe printed
pd.set_option('display.max_columns', None)
# prevents columns from wrapping onto now lines
pd.set_option('display.width', None)

# =====================================================================
# CONSTANTS
# =====================================================================

SHOTS_FILE = os.path.join("shot_data", "all_shots.pkl")
KEY_PASSES_FILE = os.path.join("shot_data", "key_passes.pkl")

GOAL_X, GOAL_Y = 120.0, 40.0 # StatsBomb center goal coordinates, in yards
HALF_GOAL_WIDTH = 4.0 # Goal is 8 yards wide

# Candidate features
NUMERIC_FEATURES = ["distance", "angle", "minute", "prior_shots_in_match"]
BINARY_FEATURES = ["is_home", "has_scored_in_match", "shot_first_time", "shot_one_on_one",
                   "shot_aerial_won", "under_pressure", "shot_open_goal", "shot_redirect",
                   "shot_follows_dribble"]
CATEGORICAL_FEATURES = ["shot_body_part", "shot_type", "shot_technique", "play_pattern", "player_role", "assist_type"]

# Pass types that count as a set piece assist
SET_PIECE_PASS_TYPES = ["Corner", "Free Kick", "Throw-in"]

# Columns that are not needed AFTER feature engineering
UNNEEDED_COLUMNS = ["type", "timestamp", "duration", "off_camera", "period", "position",
                    "shot_outcome","shot_end_location", "shot_deflected", "shot_saved_off_target",
                    "shot_saved_to_post", "out"]

# Complete men's league seasons (every team included): La Liga, Premier League, Serie A, Ligue 1 2015/16
# Stored as (competition_id, season_id) pairs
COMPLETE_SEASONS = [(11, 27), (2, 27), (12, 27), (7, 27)]

# Dictionary to condense specific positions into roles
ROLES = {
    # Forwards
    "Center Forward": "Forward", "Left Center Forward": "Forward", "Right Center Forward": "Forward",
    "Left Wing": "Forward", "Right Wing": "Forward", "Secondary Striker": "Forward",
    # Midfielders
    "Center Attacking Midfield": "Midfielder", "Left Attacking Midfield": "Midfielder",
    "Right Attacking Midfield": "Midfielder", "Left Center Midfield": "Midfielder",
    "Right Center Midfield": "Midfielder", "Center Midfield": "Midfielder",
    "Left Midfield": "Midfielder", "Right Midfield": "Midfielder",
    "Center Defensive Midfield": "Midfielder", "Left Defensive Midfield": "Midfielder",
    "Right Defensive Midfield": "Midfielder",
    # Defenders
    "Center Back": "Defender", "Left Center Back": "Defender", "Right Center Back": "Defender",
    "Left Back": "Defender", "Right Back": "Defender",
    "Left Wing Back": "Defender", "Right Wing Back": "Defender", "Goalkeeper": "Defender",
}

# =====================================================================
# FEATURE ENGINEERING FUNCTIONS
# =====================================================================

def add_match_info(shots_df):
    # Store home/away teams as match_info
    seasons_in_data = shots_df[["competition_id", "season_id"]].drop_duplicates()

    season_matches = []
    for _, row in seasons_in_data.iterrows():
        matches = sb.matches(competition_id = row["competition_id"], season_id = row["season_id"])
        season_matches.append(matches[["match_id", "home_team", "away_team"]])
    match_info = pd.concat(season_matches, ignore_index = True)

    # Add match_info to shots_df
    shots_df = shots_df.merge(match_info, on = "match_id", how = "left")
    shots_df["is_home"] = (shots_df["team"] == shots_df["home_team"]).astype(int)

    return shots_df

def add_prior_shots_info(shots_df):
    # Create features to track how many shots a player has already taken in a match and whether they have already scored

    # Sort shots by chronological order using StatsBomb "index" and assign 1 if the shot was a goal, 0 otherwise
    shots_df = shots_df.sort_values(["match_id", "index"]).reset_index(drop = True)
    shots_df["is_goal"] = (shots_df["shot_outcome"] == "Goal").astype(int)

    # Group shots by player (still per match) to count shots/goals
    player_in_match = shots_df.groupby(["match_id", "player_id"])
    shots_df["prior_shots_in_match"] = player_in_match.cumcount()
    shots_df["has_scored_in_match"] = ((player_in_match["is_goal"].cumsum() - shots_df["is_goal"]) > 0).astype(int)

    return shots_df

def add_location_features(shots_df):
    # Create distance and angle features

    # Distance to goal from the shot location [x, y]
    x = shots_df["location"].str[0].astype(float)
    y = shots_df["location"].str[1].astype(float)
    dx = GOAL_X - x
    dy = y - GOAL_Y
    shots_df["distance"] = np.sqrt(dx ** 2 + dy ** 2)

    # Angle in radians between the two posts as seen from the shot location
    # NOTE: Use of np.arctan2 over np.arctan is important
    shots_df["angle"] = np.arctan2(2 * HALF_GOAL_WIDTH * dx, dx ** 2 + dy ** 2 - HALF_GOAL_WIDTH ** 2)

    return shots_df

def add_player_role(shots_df):
    # Maps player position to a general role
    shots_df["player_role"] = shots_df["position"].map(ROLES)

    return shots_df

def add_assist_type(shots_df):
    # Classifies the pass that led to each shot (its key pass)
    # Checked in order, so a cross from a corner counts as "Set Piece", not "Cross":
    #   No Assist    - no key pass (rebounds, dribbles, loose balls, direct free kicks)
    #   Set Piece    - corner, free kick or throw-in
    #   Cross        - any other cross
    #   Cut Back     - pulled back from near the byline
    #   Through Ball - played into space behind the defence
    #   Other Pass   - any other pass
    key_passes = pd.read_pickle(KEY_PASSES_FILE).rename(columns = {"id": "shot_key_pass_id"})
    key_passes = key_passes.drop(columns = ["pass_assisted_shot_id"])
    shots_df = shots_df.merge(key_passes, on = "shot_key_pass_id", how = "left")

    has_key_pass = shots_df["shot_key_pass_id"].notna()
    # Every pass has a pass_height, so a shot with a key pass id but no pass_height means its pass wasn't found
    missing_passes = (has_key_pass & shots_df["pass_height"].isna()).sum()
    print("Successfully matched all key passes:", missing_passes == 0, f"({missing_passes} missing)")

    is_set_piece = shots_df["pass_type"].isin(SET_PIECE_PASS_TYPES)
    is_cross = shots_df["pass_cross"].fillna(False).astype(bool)
    is_cut_back = shots_df["pass_cut_back"].fillna(False).astype(bool)
    is_through_ball = (shots_df["pass_through_ball"].fillna(False).astype(bool)
                       | (shots_df["pass_technique"] == "Through Ball"))

    shots_df["assist_type"] = np.select(
        [~has_key_pass, is_set_piece, is_cross, is_cut_back, is_through_ball],
        ["No Assist", "Set Piece", "Cross", "Cut Back", "Through Ball"],
        default = "Other Pass")

    # Pass columns are only needed to build assist_type
    shots_df = shots_df.drop(columns = [c for c in key_passes.columns if c != "shot_key_pass_id"])

    return shots_df

# =====================================================================
# PREPROCESSING
# =====================================================================

def keep_complete_seasons(shots_df):
    # Keep only shots whose (competition_id, season_id) pair is a complete season
    season_pairs = shots_df.set_index(["competition_id", "season_id"]).index
    shots_df = shots_df[season_pairs.isin(COMPLETE_SEASONS)].copy()

    return shots_df

def drop_non_shot_attributes(shots_df):
    # Drop columns that are empty for every shot, these are usually related to other event types
    shots_df = shots_df.dropna(axis = 1, how = "all")

    return shots_df

def drop_penalties(shots_df):
    # Remove all penalty shots (penalty shootout = period 5 in StatsBomb)
    shots_df = shots_df[shots_df["period"] != 5].copy()
    shots_df = shots_df[shots_df["shot_type"] != "Penalty"].copy()

    return shots_df

def drop_unneeded_attributes(shots_df):
    # Drop attributes that are not needed AFTER other feature engineering has concluded
    shots_df = shots_df.drop(columns = UNNEEDED_COLUMNS, errors = "ignore")

    return shots_df

def transform_categorical_features(shots_df):

    # StatsBomb leaves True/False columns empty (NaN) when the answer is False
    # Fill empty cells with False
    for feature in BINARY_FEATURES:
        if feature in shots_df.columns:
            shots_df[feature] = shots_df[feature].fillna(False).astype(int)

    # StatsBomb leaves unused Categorical features columns empty (NaN)
    # Fill empty cells with "None"
    for feature in CATEGORICAL_FEATURES:
        if feature in shots_df.columns:
            shots_df[feature] = shots_df[feature].fillna("None").astype(str)

    return shots_df

# =====================================================================
# VALIDATION
# =====================================================================

def check_result(shots_df):

    # Check number of seasons kept
    print("Number of seasons kept:", shots_df[["competition_id", "season_id"]].drop_duplicates().shape[0])

    # Check drop_non_shot_attributes(shots_df) worked
    always_empty = shots_df.columns[shots_df.isna().all()].tolist()
    print("Successfully dropped non-shot related features:", 0 == len(always_empty))

    # Check add_match_info worked
    print("Successfully merged match_info:", 0 == shots_df["home_team"].isna().sum())

    # Check add_prior_shots_info worked
    print("Successfully created prior_shots_in_match:", 0 == shots_df["prior_shots_in_match"].isna().sum())
    print("Successfully created has_scored_in_match:", 0 == shots_df["has_scored_in_match"].isna().sum())

    # Check add_location_features worked
    print("Successfully created distance:", 0 == shots_df["distance"].isna().sum())
    print("Successfully created angle:", 0 == shots_df["angle"].isna().sum())

    # Check add_player_role worked
    print("Successfully created player_role:", 0 == shots_df["player_role"].isna().sum())

    # Check add_assist_type worked (key pass matching is checked inside add_assist_type)
    print("Assist types:\n", shots_df["assist_type"].value_counts())

    # Check drop_penalties worked
    print("Successfully removed penalties:", 0 == (shots_df["shot_type"] == "Penalty").sum())

    # Check transform_categorical_features worked
    binary_check = True
    for feature in BINARY_FEATURES:
        if feature in shots_df.columns and shots_df[feature].isna().sum() > 0:
            binary_check = False
    print("Successfully filled binary features:", binary_check)

    cat_check = True
    for feature in CATEGORICAL_FEATURES:
        if feature in shots_df.columns and shots_df[feature].isna().sum() > 0:
            cat_check = False
    print("Successfully filled categorical features:", cat_check)

# =====================================================================
# MAIN
# =====================================================================

def main():

    shots_df = pd.read_pickle(SHOTS_FILE)

    # Preprocessing
    shots_df = keep_complete_seasons(shots_df)
    shots_df = drop_non_shot_attributes(shots_df)
    shots_df = add_match_info(shots_df)
    shots_df = add_prior_shots_info(shots_df)
    shots_df = add_location_features(shots_df)
    shots_df = add_player_role(shots_df)
    shots_df = add_assist_type(shots_df)
    shots_df = drop_penalties(shots_df)
    shots_df = transform_categorical_features(shots_df)
    shots_df = drop_unneeded_attributes(shots_df)

    check_result(shots_df)

    #print(shots_df.columns.tolist())

    # Used to access df in other files
    shots_df.to_pickle(os.path.join("shot_data", "shots_df.pkl"))


if __name__ == "__main__":
    main()
