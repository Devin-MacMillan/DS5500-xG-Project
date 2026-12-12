"""
downloadKeyShots.py: Downloads the pass before each shot

- Run after downloadShots.py
- Required to engineer assist_type for baseline model 

Caution: Initial download takes 40ish minutes
"""
# import statements
import pandas as pd
import os
import time
import warnings
# suppresses error message for lack of credentials
warnings.filterwarnings("ignore", message = "credentials were not supplied")
# connects to statsbombpy
from statsbombpy import sb

from preprocessing import COMPLETE_SEASONS

SAVE_FOLDER = "shot_data"
os.makedirs(SAVE_FOLDER, exist_ok = True)

# Pass attributes needed to work out assist type (columns missing from a match are filled with NaN)
KEY_PASS_COLUMNS = ["id", "pass_assisted_shot_id", "pass_type", "pass_technique", "pass_height",
                    "pass_cross", "pass_cut_back", "pass_through_ball"]


def single_season_key_pass_file(competition_id, season_id):
    # sets filename for all the key passes in a single season
    return os.path.join(SAVE_FOLDER, f"key_passes_comp{competition_id}_season{season_id}.pkl")


# downloads each complete season's key passes, skipping seasons already saved
for competition_id, season_id in COMPLETE_SEASONS:
    filepath = single_season_key_pass_file(competition_id, season_id)
    if os.path.exists(filepath):
        print(f"Key passes for competition {competition_id}, season {season_id} already downloaded")
        continue

    season_matches = sb.matches(competition_id = competition_id, season_id = season_id)
    print(f"Downloading key passes for competition {competition_id}, season {season_id} ({len(season_matches)} matches)")
    season_start_time = time.time()

    current_season_key_passes = []
    for match_id in season_matches["match_id"]:
        match_events = sb.events(match_id = match_id)
        # key passes are the passes that led directly to a shot
        key_passes = match_events[(match_events["type"] == "Pass") & match_events["pass_assisted_shot_id"].notna()]
        current_season_key_passes.append(key_passes.reindex(columns = KEY_PASS_COLUMNS))

    pd.concat(current_season_key_passes, ignore_index = True).to_pickle(filepath)
    print(f"Download finished in {(time.time() - season_start_time) / 60:.2f} minutes")


# combines all seasons into one file for preprocessing.py
all_key_passes = pd.concat([pd.read_pickle(single_season_key_pass_file(c, s)) for c, s in COMPLETE_SEASONS], ignore_index = True)
all_key_passes.to_pickle(os.path.join(SAVE_FOLDER, "key_passes.pkl"))
print(f"Saved {len(all_key_passes)} key passes")
