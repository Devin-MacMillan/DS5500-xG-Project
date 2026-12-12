# DS5500-xG-Project

Expected Goals (xG) is a metric used in football statistics to assess the quality of a scoring opportunity by assigning the probability it leads to a goal. xG is most commonly applied by aggregating individual shot xGs per-player or per-team for a game or season to evaluate performance. However, common features used to calculate xG neglect greater context of the match, focusing solely on specific attributes of the shot itself. We proposed 15 additional context features to improve xG predictions upon four baseline features. Forward selection and backward elimination were used to identify which candidates increased model performance, retaining only five features that reduced log loss by a minimum threshold. Logistic regression models trained on four baseline features and an expanded feature set were compared against a baseline predicting the average goal rate and StatsBomb’s xG model. We demonstrated that added context increases model performance and identified which contextual features are most valuable for predicting xG. Our results improve model interpretability for fans and give useful insight to players and coaches to evaluate performance and adjust tactical approaches.

REQUIREMENTS:

Install the following libraries:

- statsbombpy
- pandas
- numpy
- scikit-learn
- mlxtend
- matplotlib

```
pip install statsbombpy pandas numpy scikit-learn mlxtend matplotlib
```

RUN ORDER:

Run files in the following order:

1. `downloadShots.py`
2. `downloadKeyPasses.py`
3. `preprocessing.py`
4. `featureSelection.py`
5. `trainModel.py`
