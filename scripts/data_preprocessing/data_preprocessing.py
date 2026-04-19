import pandas as pd

data_dir = "data/raw/ecommerce_dataset.csv"
df = pd.read_csv (data_dir, header=0)

# compute median for missing values based on column and impute missing data
df = df.fillna({
    "Tenure": df["Tenure"].median(),
    "WarehouseToHome": df["WarehouseToHome"].median(),
    "HourSpendOnApp": df["HourSpendOnApp"].median(),
    "OrderAmountHikeFromlastYear": df["OrderAmountHikeFromlastYear"].median(),
    "CouponUsed": df["CouponUsed"].median(),
    "OrderCount": df["OrderCount"].median(),
    "DaySinceLastOrder": df["DaySinceLastOrder"].median()
})

int_cols = ["Tenure", "WarehouseToHome", "HourSpendOnApp", "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount", "DaySinceLastOrder" ]
df[int_cols] = df[int_cols].round().astype(int)

# save cleaned data
df.to_csv("data/processed/cleaned_data.csv", index=False)