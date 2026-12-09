import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SHOTS_FILE = os.path.join("shot_data", "complete_season_shots.pkl")

#test
print(f"Loaded {SHOTS_FILE}: {pd.read_pickle(SHOTS_FILE).shape[0]:,} shots, {pd.read_pickle(SHOTS_FILE).shape[1]} columns")