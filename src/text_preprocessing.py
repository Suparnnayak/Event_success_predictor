import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Load text dataset
df = pd.read_csv('data/text_ratings.csv')

# Fill missing values
text_cols = ['feedback_1','feedback_2','feedback_3','feedback_4']
for col in text_cols:
    df[col] = df[col].fillna('')

# Combine feedback text
df['combined_feedback'] = df[text_cols].agg(' '.join, axis=1)

# Encode target
df['target'] = df['program_success'].map({'Successful':1, 'Unsuccessful':0})

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = tfidf.fit_transform(df['combined_feedback'])
y = df['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# XGBoost on TF-IDF
xgb_text_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_text_model.fit(X_train, y_train)

# Predict
y_pred = xgb_text_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model and TF-IDF vectorizer
with open('artifacts/xgb_text_model.pkl', 'wb') as f:
    pickle.dump(xgb_text_model, f)

with open('artifacts/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
