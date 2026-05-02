import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_preprocessing import load_data, clean_data, scale_features
from src.model_training import prepare_data, handle_imbalance, split_data, train_models
from src.evaluation import evaluate_model
from src.predict import predict_transaction

# Ensure folders exist
os.makedirs("images", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ---------------------------
# 1. Load Data
# ---------------------------
df = load_data("data/raw/creditcard.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# ---------------------------
# 2. Clean Data
# ---------------------------
df = clean_data(df)

# ---------------------------
# 3. EDA (Class Distribution)
# ---------------------------
plt.figure()
sns.countplot(x='Class', data=df)
plt.title("Class Distribution")
plt.savefig("images/class_distribution.png")
plt.show()

# ---------------------------
# 4. Preprocessing
# ---------------------------
df = scale_features(df)

# ---------------------------
# 5. Prepare Data
# ---------------------------
X, y = prepare_data(df)

# ---------------------------
# 6. Handle Imbalance
# ---------------------------
X_res, y_res = handle_imbalance(X, y)

# ---------------------------
# 7. Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = split_data(X_res, y_res)

# ---------------------------
# 8. Train Models
# ---------------------------
models = train_models(X_train, y_train)

# ---------------------------
# 9. Evaluate Models
# ---------------------------
for name, model in models.items():
    evaluate_model(model, X_test, y_test, name)

# ---------------------------
# 10. Prediction Example
# ---------------------------
sample = X_test.iloc[0].values
result = predict_transaction(models['Random Forest'], sample)

print("\nSample Prediction:", result)