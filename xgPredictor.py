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
competitions = sb.competitions()


# removes limit on number of columns in dataframe printed
pd.set_option('display.max_columns', None)

# prevents columns from wrapping onto now lines
pd.set_option('display.width', None)




# code to build logistic regression predictor model


# set constant variables for number of training leagues and folder to store per-season data
NUM_SEASONS = 5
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
