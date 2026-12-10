"""
featureSelection.py: Selects best features for model training using forward selection and backwards elimination.

Data Transformation:
- Adapts df to work with log reg by one-hot encoding categorical attributes
- Groups one-hot encoded attributes with their original category
- Scales columns (see make_model())

Mlxtend Sequential Feature Selector:
- 
"""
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

# removes limit on number of columns in dataframe printed
pd.set_option('display.max_columns', None)
# prevents columns from wrapping onto now lines
pd.set_option('display.width', None)

# =====================================================================
# CONSTANTS
# =====================================================================

SHOTS_FILE = os.path.join("shot_data", "shots_df.pkl")

# Candidate features
NUMERIC_FEATURES = ["distance", "angle", "minute", "prior_shots_in_match"]
BINARY_FEATURES = ["is_home", "has_scored_in_match", "shot_first_time", "shot_one_on_one",
                   "shot_aerial_won", "under_pressure", "shot_open_goal", "shot_redirect",
                   "shot_follows_dribble"]
CATEGORICAL_FEATURES = ["shot_body_part", "shot_type", "shot_technique", "play_pattern", "player_role"]

# Mlxtend constants
 
# Probably remove this so it can never be toggled off 
#USE_FEATURE_GROUPS = True # Keeps categorical features "together"
MIN_IMPROVEMENT = 0.0005   # NOTE: Decide what we want here

# =====================================================================
# MODEL SETUP
# =====================================================================

def feature_table(shots_df):
    # Log reg needs numeric data to work with, so categorical attributes need to be transformed

    # Separate numeric and categorical features, checks feature is in df to prevent errors
    numeric = [f for f in NUMERIC_FEATURES + BINARY_FEATURES if f in shots_df.columns]
    categorical = [f for f in CATEGORICAL_FEATURES if f in shots_df.columns]

    # One-hot encoding on categorical features

    dummies = pd.get_dummies(shots_df[categorical], prefix_sep = "=", dtype = int)
    # Reference level is whichever "option" for each categorical variable is the most common
    reference = {f: shots_df[f].value_counts().index[0] for f in categorical}
    dummies = dummies.drop(columns = [f"{f}={reference[f]}" for f in categorical])

    # Joins numeric attributes and new one-hot encoded categorical attributes
    # Returns baselines for later reference
    return pd.concat([shots_df[numeric], dummies], axis = 1), reference


def rename_to_category(column):
    # Renames categories whose names got "split" in feature_table()
    # Ex: shot_body_part=Head -> shot_body_part
    return column.split("=")[0]


def make_feature_groups(X):
    # X is the feature table
    # Makes feature groups used by Mlxtend so it can add/remove all of a categorical variable at once
    groups_by_feature = {}
    for position, column in enumerate(X.columns):
        groups_by_feature.setdefault(rename_to_category(column), []).append(position)
    return list(groups_by_feature.values())


def make_model():
    # Set up logistic regression model, scale columns
    return Pipeline([("scale", StandardScaler()),("logreg", LogisticRegression())])

# =====================================================================
# RUN MLXTEND SEQUENTIAL FEATURE SELECTOR
# =====================================================================

def run_selection(X, y, match_ids, forward, feature_groups):
    # Runs forward selection or backward elimiation and shows the steps taken
    # Pass function forward = True for forward selection, or forward = False for backward elimination
    # X is the feature table
    # y is the target column (is_goal)

    n = len(feature_groups)
    selector = SequentialFeatureSelector(
        make_model(),
        k_features = (1, n),
        forward = forward,
        floating = False,
        scoring = "neg_log_loss",
        cv = GroupKFold(),  # Groups shots by match_ids
        feature_groups = feature_groups,
    )
    selector.fit(X, y, groups = match_ids)

    # Record each step taken and the associated log loss
    selection_record = {}
    for n_features, step in selector.subsets_.items():
        selection_record[n_features] = (set(step["feature_names"]), -step["avg_score"]) #avg_score is negative log loss
    return selection_record

def format_category_names(columns):
    # Convert sseparated categorical feature names back into their original names and recombines them for clear printing

    return ", ".join(sorted({rename_to_category(c) for c in columns}))






# =====================================================================
# TURNS FORWARD AND BACKWARD PASSES INTO A TABLE OF STEPS
# =====================================================================

def forward_steps(path, baseline_loss):
    # determines the order in which features were added, the log loss after each step, and the improvement from adding
    # each feature

    # puts the path dict's keys in order so we know the order in which features were added
    num_features = sorted(path)
    steps = []
    # before the first feature was added, log loss is the baseline value
    all_previous_features, previous_log_loss = set(), baseline_loss()
    for num in num_features:
        features_used, loss = path[num]

        # NOTE: MAYBE NEED TO CHECK IF THE format_category_names() FUNCTION WORKS AS INTENDED FOR THIS
        steps.append({"step": len(steps) + 1, "features_added": format_category_names(features_used - all_previous_features), "log_loss_after": loss, "improvement": previous_log_loss - loss})
        all_previous_features, previous_log_loss = features_used, loss
    steps = pd.DataFrame(steps)

    # keeps all the steps that improve the log loss
    too_small_improvement = steps["improvement"] < MIN_IMPROVEMENT
    stop = too_small_improvement.idxmax() if too_small_improvement.any() else len(steps)
    steps["selected"] = steps.index < stop
    selected_features = path[num_features[stop - 1]][0] if stop > 0 else set()
    return steps, selected_features
