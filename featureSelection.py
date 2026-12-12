"""
featureSelection.py: Selects best features for model training using forward selection and backwards elimination.

- Run after downloadShots.py, downloadKeyPasses.py, and preprocessing.py

Uses mlxtend SequentialFeatureSelector. Find more info here: https://rasbt.github.io/mlxtend/user_guide/feature_selection/SequentialFeatureSelector/

Data Transformation:
- Adapts df to work with log reg by one-hot encoding categorical attributes
- Groups one-hot encoded attributes with their original category
- Scales columns (see make_model())

Mlxtend Sequential Feature Selector:
- Baseline model is always trained on BASELINE_FEATURES (angle, assist_type, distance, shot_body_part)
- Runs forward selection starting with the baseline features
- Runs backward selection starting with all features, never removing a baseline feature
- Keeps categorical variables' one-hot encoded columns grouped, so they are added/removed together
- Scored candidates with cross validated log loss
- Folds grouped by match to prevent shots from the same match appearing in both training and test samples
- Prints each step of both selectors

Mlxtend Constants:
- MIN_IMPROVEMENT can be changed, but we set to 0.0005 
- Default k for k folds is 5, do not change this

"""
# import statements
import os
import time
import warnings
import pickle

import numpy as np
import pandas as pd
from mlxtend.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# suppresses error "Unknown solver options: iprint"
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")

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
CATEGORICAL_FEATURES = ["shot_body_part", "shot_type", "shot_technique", "play_pattern", "player_role", "assist_type"]

# Features the baseline model is trained on. These are in every model selection tries and are never removed
BASELINE_FEATURES = ["angle", "assist_type", "distance", "shot_body_part"]

# Mlxtend constants

MIN_IMPROVEMENT = 0.0005   # NOTE: Keep this value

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


def baseline_columns(X):
    # Positions of the feature table columns that belong to the baseline features
    # (includes every one-hot column of a categorical baseline feature)
    return tuple(position for position, column in enumerate(X.columns) if rename_to_category(column) in BASELINE_FEATURES)


def make_model():
    # Set up logistic regression model, scale columns
    return Pipeline([("scale", StandardScaler()),("logreg", LogisticRegression())])


def make_cv():
    # Ensures same folds are used for both directions, allowing comparable log losses
    return GroupKFold()

# =====================================================================
# RUN MLXTEND SEQUENTIAL FEATURE SELECTOR
# =====================================================================

def run_selection(X, y, match_ids, forward, feature_groups, fixed_columns):
    # Runs forward selection or backward elimination and shows the steps taken
    # Pass function forward = True for forward selection, or forward = False for backward elimination
    # X is the feature table
    # y is the target column (is_goal)
    # fixed_columns are the baseline columns, which are kept in every feature set mlxtend tries

    # k_features counts feature groups. The smallest set is the baseline features alone
    n = len(feature_groups)
    num_baseline_groups = len({rename_to_category(X.columns[i]) for i in fixed_columns})
    selector = SequentialFeatureSelector(
        make_model(),
        k_features = (num_baseline_groups, n),
        forward = forward,
        floating = False,
        scoring = "neg_log_loss",
        cv = make_cv(),
        feature_groups = feature_groups,
        fixed_features = fixed_columns,
    )
    selector.fit(X, y, groups = match_ids) # Groups shots by match_ids

    # Record each step taken and the associated log loss
    selection_record = {}
    for n_features, step in selector.subsets_.items():
        # fixed an error "KeyError: 'feature_names'"
        feature_names = [X.columns[i] for i in step["feature_idx"]]
        selection_record[n_features] = (set(feature_names), -step["avg_score"])


        # selection_record[n_features] = (set(step["feature_names"]), -step["avg_score"]) #avg_score is negative log loss
    return selection_record

def format_category_names(columns):
    # Convert separated categorical feature names back into their original names and recombines them for clear printing

    return ", ".join(sorted({rename_to_category(c) for c in columns}))

# =====================================================================
# TURNS FORWARD AND BACKWARD PASSES INTO A TABLE OF STEPS
# =====================================================================

# AI used for table construction and formatting
def forward_steps(path):
    # determines the order in which features were added, the log loss after each step, and the improvement from adding
    # each feature

    # puts the path dict's keys in order so we know the order in which features were added
    # the smallest set in the path is the baseline model, so it is step 0
    num_features = sorted(path)
    baseline_features, baseline_loss = path[num_features[0]]
    steps = [{"step": 0, "features_added": "(baseline: " + format_category_names(baseline_features) + ")", "log_loss_after": baseline_loss, "improvement": 0.0}]
    all_previous_features, previous_log_loss = baseline_features, baseline_loss
    for num in num_features[1:]:
        features_used, loss = path[num]
        steps.append({"step": len(steps), "features_added": format_category_names(features_used - all_previous_features), "log_loss_after": loss, "improvement": previous_log_loss - loss})
        all_previous_features, previous_log_loss = features_used, loss
    # turns list of dictionaries into a dataframe/table
    steps = pd.DataFrame(steps)

    # keeps all the steps that improve the log loss by more than the threshold
    too_small_improvement = steps["improvement"] < MIN_IMPROVEMENT
    too_small_improvement.iloc[0] = False # Row 0 is the baseline, not an added feature
    # if all steps are larger than the threshold, they're all kept
    stop = too_small_improvement.idxmax() if too_small_improvement.any() else len(steps)
    # selects the features that help reduce log loss by at least the threshold (baseline row is not "selected")
    steps["selected"] = (steps.index > 0) & (steps.index < stop)
    selected_features = path[num_features[stop - 1]][0]
    return steps, selected_features

def backward_steps(path):
    # determines the order in which features were removed, the log loss after each step, and how much log loss went
    # up from removing each feature
    # Negative cost means removing the feature actually made the model better

    # puts the path dict's keys in descending order, full model first and then getting smaller
    num_features = sorted(path, reverse = True)
    full_features, full_loss = path[num_features[0]]
    steps = [{"step": 0, "features_removed": "(start: all features)", "log_loss_after": full_loss, "cost": 0.0}]
    previous_features, previous_log_loss = full_features, full_loss
    for num in num_features[1:]:
        features_used, loss = path[num]
        steps.append({"step": len(steps), "features_removed": format_category_names(previous_features - features_used), "log_loss_after": loss, "cost": loss - previous_log_loss})
        previous_features, previous_log_loss = features_used, loss
    # turns list of dictionaries into a dataframe/table
    steps = pd.DataFrame(steps)

    # keeps removing features until log loss gets bigger (more than MIN_IMPROVEMENT)
    too_costly = steps["cost"] >= MIN_IMPROVEMENT
    too_costly.iloc[0] = False # Row 0 is the starting point (all features), so it can never be where elimination stops
    stop = too_costly.idxmax() if too_costly.any() else len(steps) # Keeps the feature from the first costly removal step
    steps["removed"] = (steps.index > 0) & (steps.index < stop)
    selected_features = set(path[num_features[stop - 1]][0])
    return steps, selected_features

# =====================================================================
# MAIN
# =====================================================================

def print_selected(title, selected_features, reference):
    # Prints the final feature set, marking which features are in the baseline model
    names = sorted({rename_to_category(c) for c in selected_features})
    print(f"{title} Selected features:")
    for name in names:
        ref_level = f"  (Reference level: {reference[name]})" if name in reference else ""
        baseline = "  [baseline]" if name in BASELINE_FEATURES else ""
        print(f"  - {name}{ref_level}{baseline}") # Prints what was used as ref level for categorical variables, nothing for numeric or binary variables
    print()

def main():

    shots_df = pd.read_pickle(SHOTS_FILE)

    X, reference = feature_table(shots_df)
    y = shots_df["is_goal"].astype(int)
    match_ids = shots_df["match_id"].to_numpy()


    # Splits data into training and test set (by match_ids) before feature selection and model training
    groupShuffleSplit = GroupShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)
    training_index, test_index = next(groupShuffleSplit.split(X, y, groups=match_ids))

    # Saves the training and test sets as .pkl files for model training
    for name, index in [("train", training_index), ("test", test_index)]:
        split_df = X.iloc[index].copy()
        split_df["is_goal"] = y.iloc[index].to_numpy()
        split_df["match_id"] = match_ids[index]
        if name == "test":
            split_df["shot_statsbomb_xg"] = shots_df["shot_statsbomb_xg"].iloc[index].to_numpy()
        filename = f"{name}_shots.pkl"
        split_df.to_pickle(os.path.join("shot_data", filename))

    # Makes sure only the training data is used for feature selection
    X = X.iloc[training_index].reset_index(drop = True)
    y = y.iloc[training_index].reset_index(drop = True)
    match_ids = match_ids[training_index]
    feature_groups = make_feature_groups(X)
    fixed_columns = baseline_columns(X)

    forward_path = run_selection(X, y, match_ids, forward = True, feature_groups = feature_groups, fixed_columns = fixed_columns)
    forward_table, forward_selected = forward_steps(forward_path)
    print(f"Baseline log loss ({', '.join(BASELINE_FEATURES)}): {forward_table['log_loss_after'].iloc[0]}")
    print()
    print("Forward Selection steps:")
    print(forward_table.to_string(index = False)) # Index = False removes index row from pandas df printing
    print_selected("Forward Selection", forward_selected, reference)

    # Save forward selection features as a .pkl file
    with open(os.path.join("shot_data", "selected_features.pkl"), "wb") as f:
        pickle.dump(sorted(forward_selected), f)

    backward_path = run_selection(X, y, match_ids, forward = False, feature_groups = feature_groups, fixed_columns = fixed_columns)
    backward_table, backward_selected = backward_steps(backward_path)
    print("Backward Elimination steps:")
    print(backward_table.to_string(index = False))
    print_selected("Backward Elimination", backward_selected, reference)


    # Features added on top of the baseline by each direction
    forward_features = {rename_to_category(c) for c in forward_selected} - set(BASELINE_FEATURES)
    backward_features = {rename_to_category(c) for c in backward_selected} - set(BASELINE_FEATURES)
    print("Added to baseline by both models:", ", ".join(sorted(forward_features & backward_features)) or "none")
    print("Forward only:", ", ".join(sorted(forward_features - backward_features)) or "none")
    print("Backward only:", ", ".join(sorted(backward_features - forward_features)) or "none")


if __name__ == "__main__":
    main()

