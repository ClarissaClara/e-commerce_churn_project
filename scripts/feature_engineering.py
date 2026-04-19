import pandas as pd
import numpy as np

data_dir = "data/processed/cleaned_data.csv"
df = pd.read_csv(data_dir,header=0)

# new column determining customer value based on the order count multiplied by percentage increase in orders from last year
df["CustomerValue"] = df["OrderCount"] * df["CashbackAmount"]

# create three tiered segments based on customer value
df["Segments"] = pd.qcut(
    df["CustomerValue"],
    q=3,
    labels=["LowValue", "MediumValue", "HighValue"]
)

# encoding using one hot encoder
from sklearn.preprocessing import OneHotEncoder
categorical_columns = df.select_dtypes(exclude=[np.number]).columns
print(categorical_columns)

ohe = OneHotEncoder(sparse_output=False, drop=None)

encoded_array = ohe.fit_transform(df[categorical_columns])

encoded_df = pd.DataFrame(
    encoded_array,
    columns=ohe.get_feature_names_out(categorical_columns)
)
df = df.drop(columns=categorical_columns)
df = pd.concat([df,encoded_df],axis=1)

# save engineered data
df["CashbackAmount"] = df["CashbackAmount"].round(2)
df["CustomerValue"] = df["CustomerValue"].round(2)
df.to_csv("data/processed/final_data.csv", index=False)