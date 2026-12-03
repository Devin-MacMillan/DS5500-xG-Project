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
matches = sb.matches(competition_id = 11, season_id = 90) # picks La Liga 2020/21 season
print(type(matches)) # pandas df
print("Length: ", len(matches), "matches")
# print(matches.head())
print(matches)

# data from a single match
match_18245_data = sb.events(match_id = 18245) # match_id=18245 is for Real Madrid vs Liverpool in UCL final 2019
# event raw file: https://raw.githubusercontent.com/hudl/open-data/refs/heads/master/data/events/18245.json
print(type(match_18245_data))
print("Shape: ", match_18245_data.shape)
print(match_18245_data.head(10))
