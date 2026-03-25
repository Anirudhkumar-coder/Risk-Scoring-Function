# data_gen.py
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
import os

def generate_dataset(n_samples=2000, random_state=42):
    X, y = make_classification(
        n_samples=n_samples, n_features=3, n_informative=3,
        n_redundant=0, n_clusters_per_class=1, flip_y=0.03,
        class_sep=1.0, random_state=random_state
    )
    df = pd.DataFrame(X, columns=[
        'historical_incidents', 'vulnerability_index', 'exposure_score'
    ])

    # scale to positive ranges (just for realism)
    df['historical_incidents'] = (df['historical_incidents'] - df['historical_incidents'].min()) / (df['historical_incidents'].max()-df['historical_incidents'].min()) * 10
    df['vulnerability_index'] = (df['vulnerability_index'] - df['vulnerability_index'].min()) / (df['vulnerability_index'].max()-df['vulnerability_index'].min()) * 100
    df['exposure_score'] = (df['exposure_score'] - df['exposure_score'].min()) / (df['exposure_score'].max()-df['exposure_score'].min()) * 50

    rng = np.random.RandomState(random_state)
    # zone features
    df['zone_population'] = rng.randint(100, 50000, size=n_samples)
    df['infrastructure_importance'] = rng.randint(1, 10, size=n_samples)
    df['proximity_to_hazard_km'] = np.round(np.abs(rng.normal(loc=5.0, scale=3.0, size=n_samples)), 2)

    df['incident'] = y
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/risk_dataset.csv', index=False)
    return df

if __name__ == '__main__':
    df = generate_dataset()
    print("Saved data/risk_dataset.csv; sample:")
    print(df.head())
