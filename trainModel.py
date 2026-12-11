"""
trainModel.py: Trains a logistic regression model on the selected features in the training set, and tests on the test set

- loads selected features and training/test sets from pickle files
- trains a logistic regression model on the training set
- tests the model on the test set
- creates very basic predictor for baseline comparison
- reports results for the baseline, our model, and the statsbomb predictor
- checks calibration relative to actual goal rate
- plots calibration curve
"""

# import statements
import os
import warnings
import pickle

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve, CalibrationDisplay
import matplotlib.pyplot as plt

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



# trains the model on the training set
# NOTE: I think we want to keep this matching with the pipeline in make_model() in featureSelection.py for consistency
model = Pipeline([("scale", StandardScaler()),("logreg", LogisticRegression())])
model.fit(train_df[features], train_df["is_goal"])


# evaluates the model on the test set
test_predictions = model.predict_proba(test_df[features])[:, 1] # second column (index 1) has the probability of a goal
# creates a very basic baseline from average goal rate for baseline comparison
baseline_avg_predictions = [train_df["is_goal"].mean()] * len(test_df)


# reports results
print(f"Baseline log loss: {log_loss(test_df["is_goal"], baseline_avg_predictions):.4f}")
print(f"Model log loss: {log_loss(test_df["is_goal"], test_predictions):.4f}")
print(f"Statsbomb xg log loss: {log_loss(test_df["is_goal"], test_df["shot_statsbomb_xg"]):.4f}")
print()
print(f"Baseline Brier Score: {brier_score_loss(test_df["is_goal"], baseline_avg_predictions):.4f}")
print(f"Model Brier Score: {brier_score_loss(test_df["is_goal"], test_predictions):.4f}")
print(f"Statsbomb xg Brier Score: {brier_score_loss(test_df["is_goal"], test_df["shot_statsbomb_xg"]):.4f}")
print()
print(f"Baseline ROC AUC: {roc_auc_score(test_df["is_goal"], baseline_avg_predictions):.4f}")
print(f"Model ROC AUC: {roc_auc_score(test_df["is_goal"], test_predictions):.4f}")
print(f"Statsbomb xg ROC AUC: {roc_auc_score(test_df["is_goal"], test_df["shot_statsbomb_xg"]):.4f}")
print()

# tests calibration (i.e. for probability of p, do roughly p proportion of those shots lead to goals?)
# creating bins with equal number of shots using strategy="quantile"
actual_goal_rate, predicted_goal_rate = calibration_curve(test_df["is_goal"], test_predictions, n_bins=15, strategy="quantile")
print("Calibration curve (predicted, actual goal rate):")
for predicted_rate, actual_rate in zip(predicted_goal_rate, actual_goal_rate):
    print(f"{predicted_rate:.4f}, {actual_rate:.4f}")


# plots calibration curve for our model and the Statsbomb xg model
figure, axes = plt.subplots(figsize=(10, 10))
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

