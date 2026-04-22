import pandas as pd

def create_data():
    actual = [1,0,1,1,0,1,0,0,1,1,0,1,0,1,0,1,0,0,1,1]
    predicted = [1,0,1,0,0,1,0,1,1,1,0,1,0,0,0,1,0,1,1,1]

    return pd.DataFrame({"Actual": actual, "Predicted": predicted})