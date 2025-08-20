# src/convert_target_numeric.py
import pandas as pd

# Load your text ratings CSV
text_df = pd.read_csv("data/text_ratings.csv")

# Map 'Successful' -> 1, 'Unsuccessful' -> 0
text_df['program_success_numeric'] = text_df['program_success'].map({
    'Successful': 1,
    'Unsuccessful': 0
})

# Optional: Drop the original text column if you want
# text_df.drop('program_success', axis=1, inplace=True)

# Save the updated dataframe to your numerical ratings CSV
text_df.to_csv("data/ratings_clean.csv", index=False)

print("program_success converted to numeric and saved in ratings_clean.csv")
