# loadMatches.py

# import statements
import pandas as pd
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


# code for looping through an entire competition's worth of games

# looks at all competitions in the data
competition_list = sb.competitions()
"""
print("Shape: ", competition_list.shape)
print("Columns: ", competition_list.columns.to_list())
print("Rows: ", competition_list.index.to_list())
print()
"""

# cleans df to reduce number of attributes

competition_attributes = ["competition_id", "competition_name", "season_id", "season_name", "country_name", "competition_gender"]
competition_list_cleaned = competition_list[competition_attributes]
"""
print("Shape: ", competition_list_cleaned.shape)
print("Columns: ", competition_list_cleaned.columns.to_list())
# print("Rows: ", competition_list_cleaned.index.to_list())
print()
"""

# list the names of the competitions
"""
print("Competitions")
print(competition_list_cleaned)
print()
"""

# code to loop through the competitions (in competitions file) and find number of matches (in matches file)
match_counts = []
for _, row in competition_list_cleaned.iterrows():
    current_competition_matches = sb.matches(competition_id = row["competition_id"], season_id = row["season_id"])
    num_matches = len(current_competition_matches)
    match_counts.append(num_matches)

competition_list_cleaned["match_count"] = match_counts


# prints (cleaned) competitions list with match counts
# print("Competitions with match counts \n", competition_list_cleaned)print()


# sums all the matches in the competitions
total_matches = competition_list_cleaned["match_count"].sum()
print("Total matches: ", total_matches) # 3961 matches in total


# sorts competition list, starting with competition with most matches in the data
competitions_sorted = competition_list_cleaned.sort_values("match_count", ascending=False)
print(competitions_sorted.head(10))
print()
top_10_competitions = competitions_sorted[:10]["competition_name"].to_list()
# print(top_10_competitions)
# print("Top 10 competitions by match count: \n", top_10_competitions)
















