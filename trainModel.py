"""
trainModel.py: Trains a logistic regression model on the selected features in the training set, and tests on the test set

- Run after downloadShots.py, downloadKeyPasses.py, preprocessing.py, and featureSelection.py

- loads selected features and training/test sets from pickle files
- trains a logistic regression model on the training set
- trains the baseline model on BASELINE_FEATURES (angle, assist_type, distance, shot_body_part) for comparison
- tests both models on the test set
- creates very basic predictor (average goal rate) for comparison
- reports results for the average goal rate, the baseline model, our model, and the statsbomb predictor
- checks calibration relative to actual goal rate
- plots calibration curve
"""

# import statements
import os
import warnings
import pickle

import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve, CalibrationDisplay
import matplotlib.pyplot as plt

# reuses featureSelection.py's model so training matches what feature selection scored
from featureSelection import make_model, rename_to_category, BASELINE_FEATURES

# suppresses error "Unknown solver options: iprint"
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")


# loads the selected features file and the training and test sets
with open(os.path.join("shot_data", "selected_features.pkl"), "rb") as f:
    features = pickle.load(f)

train_df = pd.read_pickle(os.path.join("shot_data", "train_shots.pkl"))
test_df = pd.read_pickle(os.path.join("shot_data", "test_shots.pkl"))

# confirm shot counts in training and test sets
print(f"Training on {len(train_df)} shots and testing on {len(test_df)} shots")
print(f"Selected features: {features}")
print()

# baseline model columns (includes every one-hot column of shot_body_part and assist_type)
# train/test sets are already one-hot encoded by featureSelection.py
baseline_features = [c for c in train_df.columns if rename_to_category(c) in BASELINE_FEATURES]
print(f"Baseline features: {baseline_features}")
print()

# warns if a baseline feature has no columns (e.g. assist_type when the train/test sets were made before preprocessing added it)
missing = sorted(set(BASELINE_FEATURES) - {rename_to_category(c) for c in train_df.columns})
if missing:
    print(f"WARNING: no columns found for {missing}. Rerun preprocessing.py and featureSelection.py.")
    print()


# trains our model and the baseline model on the training set
# both use make_model() from featureSelection.py so the pipeline matches feature selection
model = make_model()
model.fit(train_df[features], train_df["is_goal"])

baseline_model = make_model()
baseline_model.fit(train_df[baseline_features], train_df["is_goal"])


# evaluates the models on the test set
test_predictions = model.predict_proba(test_df[features])[:, 1] # second column (index 1) has the probability of a goal
baseline_model_predictions = baseline_model.predict_proba(test_df[baseline_features])[:, 1]
# creates a very basic predictor from average goal rate for comparison
avg_rate_predictions = [train_df["is_goal"].mean()] * len(test_df)


# reports results
print(f"Average goal rate log loss: {log_loss(test_df["is_goal"], avg_rate_predictions):.4f}")
print(f"Baseline model log loss: {log_loss(test_df["is_goal"], baseline_model_predictions):.4f}")
print(f"Model log loss: {log_loss(test_df["is_goal"], test_predictions):.4f}")
print(f"Statsbomb xg log loss: {log_loss(test_df["is_goal"], test_df["shot_statsbomb_xg"]):.4f}")
print()
print(f"Average goal rate Brier Score: {brier_score_loss(test_df["is_goal"], avg_rate_predictions):.4f}")
print(f"Baseline model Brier Score: {brier_score_loss(test_df["is_goal"], baseline_model_predictions):.4f}")
print(f"Model Brier Score: {brier_score_loss(test_df["is_goal"], test_predictions):.4f}")
print(f"Statsbomb xg Brier Score: {brier_score_loss(test_df["is_goal"], test_df["shot_statsbomb_xg"]):.4f}")
print()
print(f"Average goal rate ROC AUC: {roc_auc_score(test_df["is_goal"], avg_rate_predictions):.4f}")
print(f"Baseline model ROC AUC: {roc_auc_score(test_df["is_goal"], baseline_model_predictions):.4f}")
print(f"Model ROC AUC: {roc_auc_score(test_df["is_goal"], test_predictions):.4f}")
print(f"Statsbomb xg ROC AUC: {roc_auc_score(test_df["is_goal"], test_df["shot_statsbomb_xg"]):.4f}")
print()

# tests calibration (i.e. for probability of p, do roughly p proportion of those shots lead to goals?)
# creating bins with equal number of shots using strategy="quantile"
actual_goal_rate, predicted_goal_rate = calibration_curve(test_df["is_goal"], test_predictions, n_bins=15, strategy="quantile")
print("Calibration curve (predicted, actual goal rate):")
for predicted_rate, actual_rate in zip(predicted_goal_rate, actual_goal_rate):
    print(f"{predicted_rate:.4f}, {actual_rate:.4f}")


# plots calibration curve for our model, the baseline model, and the Statsbomb xg model
figure, axes = plt.subplots(figsize=(10, 10))
CalibrationDisplay.from_predictions(test_df["is_goal"], baseline_model_predictions, n_bins=15, strategy="quantile", name="Baseline Model", ax=axes, marker="o", color="royalblue")
CalibrationDisplay.from_predictions(test_df["is_goal"], test_predictions, n_bins=15, strategy="quantile", name="Our Model", ax=axes, marker="o", color="forestgreen")
CalibrationDisplay.from_predictions(test_df["is_goal"], test_df["shot_statsbomb_xg"], n_bins=15, strategy="quantile", name="Statsbomb xg", ax=axes, marker="o", color="firebrick")
# adds titled to plot
axes.set_xlabel("Predicted xG")
axes.set_ylabel("Actual Goal Rate")
plt.title("Calibration Curve (15 bins)")
# crops it to reduce whitespace
axes.set_xlim(0, 0.6)
axes.set_ylim(0, 0.6)
axes.set_aspect("equal")
plt.tight_layout()
plt.savefig("CalibrationCurve.png")
plt.show()

