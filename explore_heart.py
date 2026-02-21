import pandas as pd

df = pd.read_csv("heart_disease.csv")

print("Dataset loaded successfully!")

print("\nSample Data:")
print(df.head().to_string())

print("\nData Types:")
print(df.dtypes)

print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")

print("\nStatistics:")
print(df.describe(include='all').transpose())