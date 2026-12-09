# xgPredictor.py

# NOTE: NOT READY TO DO MUCH YET, BUT FIGURED I'D UPLOAD TO SHOW WHAT I'M WORKING ON

# import statements
import pandas as pd
import numpy as np
import os
import time
import warnings
# suppresses error message for lack of credentials
warnings.filterwarnings("ignore", message = "credentials were not supplied")
# connects to statsbombpy
from statsbombpy import sb
# SUGGESTION: this line is redundant -- see lines 49 and 52, competition is set again before being used
#competitions = sb.competitions()


# removes limit on number of columns in dataframe printed
pd.set_option('display.max_columns', None)

# prevents columns from wrapping onto now lines
pd.set_option('display.width', None)




# code to build logistic regression predictor model


# set constant variables for number of training leagues and folder to store per-season data
NUM_SEASONS = 15
SAVE_FOLDER = "shot_data"
os.makedirs(SAVE_FOLDER, exist_ok = True)


# function to set the name of a single season's shots
def single_season_shot_file(row):
    # sets filename for all the shots in a single season
    return os.path.join(SAVE_FOLDER, f"shots_comp{row["competition_id"]}_season{row["season_id"]}.pkl")


# counts the number of matches in each competition, season pair once and saves it ina files to avoid
# having to do it again (since it can be slow)
competitions_with_match_counts_filepath = os.path.join(SAVE_FOLDER, "competitions_with_match_counts.pkl")
# checks if the filepath already exists (to prevent from re-counting)
if os.path.exists(competitions_with_match_counts_filepath):
    print("File with competitions and match counts found")
    competitions = pd.read_pickle(competitions_with_match_counts_filepath)
else:
    print("Counting matches in each competition, season pair \n")
    competitions = sb.competitions()
    match_counts = []
    for _, row in competitions.iterrows():
        match_counts.append(len(sb.matches(competition_id = row["competition_id"], season_id = row["season_id"])))
    competitions["num_matches"] = match_counts
    competitions.to_pickle(competitions_with_match_counts_filepath)

top_n_seasons = competitions.sort_values("num_matches", ascending=False).head(NUM_SEASONS)


# estimate the time to download remaining seasons' worth of data
is_missing_season = []
for _, row in top_n_seasons.iterrows():
    already_saved = os.path.exists(single_season_shot_file(row))
    is_missing_season.append(not already_saved)
to_download = top_n_seasons[is_missing_season]

# checks if all seasons are already saved. used AI help with loop/timing code
if to_download.empty:
    print("All seasons are already downloaded")
else:
    # estimate time required to download additional seasons
    print("Need to download some seasons")
    start_time = time.time()
    sb.events(match_id = 18245) # maybe change, just copied it from my earlier test in connectToStatsbomb.py
    time_per_match = time.time() - start_time
    total_matches_to_download = to_download["num_matches"].sum()
    print(f"{time_per_match:.2f} seconds per match. {total_matches_to_download} matches to download.")
    print(f"Estimated time to download: roughly {time_per_match * total_matches_to_download / 60:.0f} minutes.")




# downloads the missing seasons of data, used AI help for loop/time code once more
for _, row in to_download.iterrows(): 
    print(f"Downloading {row["competition_name"]} {row["season_name"]} {row["num_matches"]} matches")

    season_start_time = time.time()

    current_season_matches = sb.matches(competition_id = row["competition_id"], season_id = row["season_id"])
    current_season_shots = []
    for match_id in current_season_matches["match_id"]: # SUGGESTION: iirc it is poor form to use id as a variable name because a fucntion called id() exists
        match_events = sb.events(match_id = match_id)
        match_shots = match_events[match_events["type"] == "Shot"].copy()
        # SUGGESTION: I think match_id is already stored for each shot, so line below is redundant
        #match_shots["shot_id"] = id
        current_season_shots.append(match_shots)

    # combines dataframes of each match's shots into a single one for the whole season, renumbers
    # the indices from zero, then saves the dataframe to that season's file
    pd.concat(current_season_shots, ignore_index = True).to_pickle(single_season_shot_file(row))

    # prints out time taken for the current season
    print(f"Download finished in {(time.time() - season_start_time) / 60:.2f} minutes")


# loads the chosen seasons into a single dataframe for training the model
all_season_shots = []
for _, row in top_n_seasons.iterrows():
    single_season_all_shots = pd.read_pickle(single_season_shot_file(row))
    single_season_all_shots["competition_id"] = row["competition_id"] # NOTE: Added competition ID and season ID for later sample filtering
    single_season_all_shots["season_id"] = row["season_id"]
    all_season_shots.append(single_season_all_shots)
all_shots = pd.concat(all_season_shots, ignore_index = True)

# Feature engineering for training df

# Home/away

# Store home/away teams as match_info
season_matches = []
for _, row in top_n_seasons.iterrows():
    matches = sb.matches(competition_id = row["competition_id"], season_id = row["season_id"])
    season_matches.append(matches[["match_id", "home_team", "away_team"]])
match_info = pd.concat(season_matches, ignore_index = True)

# Add match_info to shots 
all_shots = all_shots.merge(match_info, on = "match_id", how = "left")
all_shots["is_home"] = (all_shots["team"] == all_shots["home_team"]).astype(int)


# Drop penalty shootouts (Period 5 in StatsBomb)
# Not dropping full-time penalty kicks yet, as they are needed for below calculations

shots_df = all_shots[all_shots["period"] != 5].copy()

# Create features to track how many shots a player has already taken in a match and whether they have already scored

# Sort shots by chronological order using StatsBomb "index" and assign 1 if the shot was a goal, 0 otherwise
shots_df = shots_df.sort_values(["match_id", "index"]).reset_index(drop = True)
shots_df["is_goal"] = (shots_df["shot_outcome"] == "Goal").astype(int)

# Group shots by player (still per match) to count shots/goals
player_in_match = shots_df.groupby(["match_id", "player_id"])
shots_df["prior_shots_in_match"] = player_in_match.cumcount()
shots_df["has_scored_in_match"] = ((player_in_match["is_goal"].cumsum() - shots_df["is_goal"]) > 0).astype(int)

# Drop penalty kicks for final training dataset

shots_df_no_pen = shots_df[shots_df["shot_type"] != "Penalty"].copy()

# Test print

#print(shots_df_no_pen[["match_id", "minute", "team", "player", "position", "shot_type", "shot_outcome", "is_home", "is_goal", "prior_shots_in_match", "has_scored_in_match"]].head(20))

# Create df with only complete seasons (i.e. no seasons that only follow one team)

sample_shots_df = shots_df_no_pen[(shots_df_no_pen["season_id"] == 27) & (shots_df_no_pen["competition_id"].isin([11, 2, 12, 7]))].copy()

# Test print

print(sample_shots_df[["competition_id", "season_id", "match_id", "home_team", "away_team", "minute", "team", "player", "shot_type", "shot_outcome"]])

# Used to access df in other files
sample_shots_df.to_pickle(os.path.join(SAVE_FOLDER, "complete_season_shots.pkl"))