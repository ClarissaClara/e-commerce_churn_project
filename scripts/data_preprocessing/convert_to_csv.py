import pandas as pd
data_dir = "data/raw/ecommerce_dataset.xlsx"
df = pd.read_excel (data_dir, header=0)
# convert excel file to csv
df.to_csv("data/raw/ecommerce_dataset.csv", index=False)