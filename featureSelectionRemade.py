# featureSelectionRemade.py

# NOTE: started with mlxtendFeatureSelection2.py and copied/edited parts



# import statements
import os
import time
import warnings

import numpy as np
import pandas as pd
from mlxtend.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# removes limits on number of columns and rows printed and prevents wrapping onto new lines
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", None)



# setup process for shots file and parameters (cross-validation folds, threshold for log loss change to keep a feature, using CPU core)
SHOTS_FILE = os.path.join("shot_data", "full_league_shots.pkl")
NUM_FOLDS = 5
LOG_LOSS_MIN_IMPROVEMENT = 0.0005
NUM_CPUS = -1

# determines whether to keep features in entire groups (True), rather than splitting them up (False)
# e.g. False means shot_body_part becomes shot_body_part=Head, shot_body_part=Left Foot, etc.
KEEP_FEATURE_GROUPS = True

# inputs dimensions of Statsbomb pitch (120 by 80), with the goal centered at (120, 40) and 8 yards wide
GOAL_X, GOAL_Y, HALF_GOAL_WIDTH = 120.0, 40.0, 4.0

# separates potential features into their types. Excludes features than aren't known until after the shot is taken (outcome, end location, statsbomb xg, deflection)
NUMERICAL_FEATURES = ["distance", "angle", "minute", "prior_shots_in_match"]
BINARY_FEATURES = ["is_home", "has_scored_in_match", "shot_first_time", "shot_one_on_one", "shot_aerial_won",
                   "under_pressure", "shot_open_goal", "shot_redirect", "shot_follows_dribble"]
CATEGORICAL_FEATURES = ["shot_body_part", "shot_type", "shot_technique", "play_pattern"]



# prepares the features
def prepare_features(shots):









































