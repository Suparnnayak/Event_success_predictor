from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load models
with open("artifacts/xgb_model.pkl", "rb") as f:
    xgb_model = pickle.load(f)
with open("artifacts/xgb_text_model.pkl", "rb") as f:
    xgb_text_model = pickle.load(f)
with open("artifacts/tfidf_vectorizer.pkl", "rb") as f:
    tfidf_vectorizer = pickle.load(f)

@app.route('/')
def home():
    return render_template('manual_input.html')

@app.route('/predict_manual', methods=['POST'])
def predict_manual():
    # Collect inputs
    data = {
        'Ratings_': [float(request.form['Ratings_'])],
        'Ratings.1': [float(request.form['Ratings.1'])],
        'Ratings': [float(request.form['Ratings'])],
        'Ratings.2': [float(request.form['Ratings.2'])],
        'Text_Rating': [request.form['Text_Rating']]
    }
    df = pd.DataFrame(data)

    # Numerical prediction
    numerical_cols = ['Ratings_', 'Ratings.1', 'Ratings', 'Ratings.2']
    df['numerical_prediction'] = xgb_model.predict(df[numerical_cols])

    # Text prediction
    text_vec = tfidf_vectorizer.transform(df['Text_Rating'])
    df['text_prediction'] = xgb_text_model.predict(text_vec)

    # Ensemble (majority voting)
    df['final_prediction'] = df[['numerical_prediction', 'text_prediction']].mode(axis=1)[0]

    return f"Prediction: {df['final_prediction'].iloc[0]}"

if __name__ == '__main__':
    app.run(debug=True)
