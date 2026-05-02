import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    df = df.drop_duplicates()
    return df

def scale_features(df):
    scaler = StandardScaler()

    df['scaled_amount'] = scaler.fit_transform(df[['Amount']])
    df['scaled_time'] = scaler.fit_transform(df[['Time']])

    df = df.drop(['Amount', 'Time'], axis=1)
    return df