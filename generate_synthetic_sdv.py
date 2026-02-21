from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata
import pandas as pd
import numpy as np
import joblib

# Load real data
df = pd.read_csv("heart_disease.csv")

# Create metadata
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(data=df)

# Fix column types
for col in df.columns:
    if df[col].nunique() <= 2:
        metadata.update_column(column_name=col, sdtype='categorical')
    elif np.issubdtype(df[col].dtype, np.number):
        metadata.update_column(column_name=col, sdtype='numerical')
    else:
        metadata.update_column(column_name=col, sdtype='categorical')

# Create CTGAN model
model = CTGANSynthesizer(
    metadata,
    epochs=300,
    batch_size=500,
    verbose=True
)

# Train model
model.fit(df)

# Save trained model
joblib.dump(model, "ctgan_model.pkl")

# Generate synthetic data
synthetic_data = model.sample(10000)
synthetic_data.to_csv("synthetic_heart_ctgan.csv", index=False)

print("CTGAN synthetic data generated and saved to 'synthetic_heart_ctgan.csv'")