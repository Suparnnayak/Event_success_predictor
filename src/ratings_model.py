import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Load numerical dataset
df = pd.read_csv("data/ratings_clean.csv")

# Strip column names
df.columns = df.columns.str.strip()
print("Columns:", df.columns)

# Check target column values
print("Target unique values:", df['program_success'].unique())

# Features and target
X = df.drop(['program_success'], axis=1)  # drop target from features
y = df['program_success']  # target is already 0/1

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# XGBoost model
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)

# Predictions
y_pred = xgb_model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model
with open('artifacts/xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)

print("Model trained and saved successfully!")
