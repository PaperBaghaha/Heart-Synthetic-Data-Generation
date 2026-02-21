import pandas as pd
import numpy as np

# Load real dataset
real_df = pd.read_csv("heart_disease.csv")

N = 10000  # number of synthetic rows

synthetic = pd.DataFrame()

for col in real_df.columns:
    if real_df[col].dtype in ['int64', 'float64']:

        # Binary columns
        if real_df[col].nunique() <= 2:
            probs = real_df[col].value_counts(normalize=True).to_dict()
            synthetic[col] = np.random.choice(
                list(probs.keys()),
                size=N,
                p=list(probs.values())
            )

        # Continuous columns
        else:
            col_mean = real_df[col].mean()
            col_std = real_df[col].std()
            col_min = real_df[col].min()
            col_max = real_df[col].max()

            synthetic[col] = np.random.normal(
                loc=col_mean,
                scale=col_std,
                size=N
            )
            synthetic[col] = synthetic[col].clip(col_min, col_max)

    else:
        synthetic[col] = "unknown"

synthetic.to_csv("synthetic_heart_disease.csv", index=False)

print(f"Generated {N} synthetic rows and saved to 'synthetic_heart_disease.csv'")