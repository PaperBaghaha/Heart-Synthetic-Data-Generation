import pandas as pd
from sdv.metadata import SingleTableMetadata
from sdv.evaluation.single_table import evaluate_quality

# Load datasets
real_df = pd.read_csv("heart_disease.csv")
stat_df = pd.read_csv("synthetic_heart_disease.csv")
ctgan_df = pd.read_csv("synthetic_heart_ctgan.csv")

# Create metadata
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(data=real_df)

# Evaluate Statistical Method
score_stat = evaluate_quality(real_df, stat_df, metadata)

# Evaluate CTGAN Method
score_ctgan = evaluate_quality(real_df, ctgan_df, metadata)

print("\n========== RESULTS ==========")
print("Statistical Method Score:", score_stat.get("score"))
print("CTGAN Method Score:", score_ctgan.get("score"))

score_stat.to_csv("statistical_quality_report.csv", index=False)
score_ctgan.to_csv("ctgan_quality_report.csv", index=False)

print("\nQuality reports saved.")