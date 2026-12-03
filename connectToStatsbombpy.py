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

