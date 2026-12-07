# connectToStatsbomb.py

# import statements
import pandas as pd

# connects to statsbombpy
from statsbombpy import sb
competitions = sb.competitions()



# prints all competitions, seasons, and IDs
# print("Competition information:")
# print(competitions[["competition_name", "season_name", "competition_id", "season_id"]])


# removes limit on number of columns in dataframe printed
pd.set_option('display.max_columns', None)

# prevents columns from wrapping onto now lines
pd.set_option('display.width', None)


# prints matches from a certain season
"""
print("Prints all competitions")
print(competitions)
print()
"""
matches = sb.matches(competition_id = 11, season_id = 90) # picks La Liga 2020/21 season
"""
print(type(matches)) # pandas df
print("Length: ", len(matches), "matches")
print("Prints matches from a certain season")
# print(matches.head())
print(matches)
print()
"""

# data from a single match
match_18245_data = sb.events(match_id = 18245) # match_id=18245 is for Real Madrid vs Liverpool in UCL final 2019
print("This test data is from Real Madrid vs Liverpool in UCL final 2019.")
print()
# event raw file: https://raw.githubusercontent.com/hudl/open-data/refs/heads/master/data/events/18245.json
"""
print(type(match_18245_data))
print("Shape: ", match_18245_data.shape)
print("Prints data from a single match")
print(match_18245_data.head(10))
print()
"""

# check list of features for a single match
single_match_attributes = match_18245_data.columns.tolist()
"""
print("All attributes:", single_match_attributes)
print()
"""

# check types of events included in the data
event_types = match_18245_data["type"].value_counts()
"""
print("Event types: ", event_types)
print()
"""

# narrows down to "Shot" type only
shots_with_all_attributes = match_18245_data[match_18245_data["type"] == "Shot"]
"""
print("Shots: \n", shots_with_all_attributes)
print()
"""

# drop all attributes unrelated to shots
# shot_only_relevant_attributes = shots_with_all_attributes[["location", "match_id", "minute", "second", "play_pattern", "player", "player_id", "position", "related_events", "shot_aerial_won", "shot_body_part", "shot_end_location", "shot_first_time", "shot_freeze_frame", "shot_key_pass_id", "shot_one_on_one", "shot_outcome", "shot_redirect", "shot_statsbomb_xg", "shot_technique", "shot_type", "team", "team_id", "timestamp", "under_pressure"]]
# shot_only_relevant_attributes = shots_with_all_attributes[["match_id", "timestamp", "minute", "second", "team_id", "team", "player_id", "player", "position", "location", "play_pattern", "shot_aerial_won", "shot_body_part", "shot_end_location", "shot_first_time", "shot_freeze_frame", "shot_key_pass_id", "shot_one_on_one", "shot_outcome", "shot_redirect", "shot_statsbomb_xg", "shot_technique", "shot_type", "under_pressure", "related_events"]]
relevant_shot_attributes = ["match_id", "timestamp", "team_id", "team", "player_id", "player", "position", "play_pattern", "location", "shot_end_location", "shot_aerial_won", "shot_body_part", "shot_first_time", "shot_one_on_one", "shot_type", "shot_technique", "under_pressure", "shot_redirect", "shot_statsbomb_xg", "shot_outcome", "shot_key_pass_id", "shot_freeze_frame", "related_events"]
shot_only_relevant_attributes = shots_with_all_attributes[relevant_shot_attributes]
print("Shots (cleaned): \n", shot_only_relevant_attributes.head(15))
print()

# filter to goals (excludes own goals)
goals = shot_only_relevant_attributes[shot_only_relevant_attributes["shot_outcome"] == "Goal"]
print("Goals: \n", goals[["timestamp", "team", "player", "shot_statsbomb_xg"]])
print()
