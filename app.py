from flask import Flask, render_template, request
import pandas as pd
import re
import os
import gdown

# Import tool to convert text into numbers
from sklearn.feature_extraction.text import TfidfVectorizer

# Import tool to compare articles and find similarity
from sklearn.metrics.pairwise import cosine_similarity

# Import tool that converts text IDs into numbers
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Auto-download merged_df.csv from Google Drive if it doesn't exist
if not os.path.exists("merged_df.csv"):
    url = "https://drive.google.com/file/d/1Og-7p7mA_Lpc0AGikRVRpzKkERNjW1As/view?usp=sharing"
    gdown.download(url, "merged_df.csv", quiet=False, fuzzy=True)

merged_df = pd.read_csv("merged_df.csv")


# Set up the vectorizer:
# - Remove common words like "the", "is", "a"
# - Ignore words in >80% of articles (too common)
# - Ignore words in <5 articles (too rare)
# - Look at single words AND two-word phrases
vectorizer = TfidfVectorizer(
    stop_words="english", max_df=0.8, min_df=5, ngram_range=(1, 2)
)

# Convert all news articles into a table of numbers (word importance scores)
tfidf_matrix = vectorizer.fit_transform(merged_df["content"])

# Compare every article with every other article
# Result: a score between 0 (different) and 1 (similar) for each pair
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Fix messy row numbers after merging datasets
# Renumbers rows as 0, 1, 2, 3... so recommendations work correctly
merged_df = merged_df.reset_index(drop=True)


def content_base_rec(title, top_n=5):

    # Clean the user's input:
    # - remove special characters & symbols (e.g. @#$%)
    # - convert to lowercase
    # - remove extra spaces from start and end
    title = re.sub(r"\W+", " ", title).lower().strip()

    # Convert the cleaned title into numbers
    # using the same vectorizer trained on all news articles
    title_vec = vectorizer.transform([title])

    # Compare the user's search with every article in the dataset
    # flatten() converts the result into a simple 1D list of scores
    # e.g. [0.01, 0.95, 0.00, 0.87, ...]
    cosine_scores = cosine_similarity(title_vec, tfidf_matrix).flatten()

    # argsort()  → rank articles by score (lowest to highest)
    # [::-1]     → flip to get highest scores first
    # [:top_n]   → keep only the top N article positions
    indices = cosine_scores.argsort()[::-1][:top_n]

    # Fetch and return the actual article details for the top N matches
    return merged_df.loc[indices, ["news_id", "title", "category", "url"]]


# Create two separate encoders:
# one for users, one for news articles
user_encoder = LabelEncoder()
item_encoder = LabelEncoder()

# Convert messy user IDs into clean numbers
# "U7845" → 2,  "U1023" → 0,  "U5541" → 1
#
# Before:  ["U1023", "U7845", "U5541", "U1023"]
# After:   [   0,       2,       1,       0   ]
merged_df["user_enc"] = user_encoder.fit_transform(merged_df["user_id"])

# Convert messy news IDs into clean numbers
# "N101" → 0,  "N305" → 1,  "N879" → 2
#
# Before:  ["N101", "N305", "N101", "N879"]
# After:   [   0,     1,      0,      2  ]
merged_df["news_enc"] = item_encoder.fit_transform(merged_df["news_id"])

# Build a User-Article grid (like an attendance register):
#
#   index="user_enc"    → users become ROWS
#   columns="news_enc"  → articles become COLUMNS
#   values="clicked"    → fill cells with 1 (clicked) or 0 (not clicked)
#   fill_value=0        → missing data = not clicked
#
#             Art0  Art1  Art2
#   User 0  [  1,    0,    1  ]  ← clicked Art0 & Art2
#   User 1  [  0,    1,    1  ]  ← clicked Art1 & Art2
#   User 2  [  1,    1,    0  ]  ← clicked Art0 & Art1
#
user_item_matrix = merged_df.pivot_table(
    index="user_enc", columns="news_enc", values="clicked", fill_value=0
)

# Compare every user's reading habits with every other user
# Result: a grid of similarity scores between 0 and 1
#
#              Ali   Sara   John
#   Ali     [ 1.00   1.00   0.00 ]  ← Ali & Sara read same articles!
#   Sara    [ 1.00   1.00   0.00 ]
#   John    [ 0.00   0.00   1.00 ]
#
# Score = 1.0 → users have identical reading habits → recommend each other's articles!
# Score = 0.0 → users have nothing in common → don't recommend
user_simi = cosine_similarity(user_item_matrix)


def collaborative_base_rec(input_user, df, top_k=5):

    # Convert user ID (string) to its encoded number
    # e.g. "U101" (Ali) → 0
    user_idx = user_encoder.transform([input_user])[0]

    # Get Ali's similarity scores with ALL other users
    # e.g. sim_scores = [1.00, 0.95, 0.02]
    #                     Ali   Sara  John
    # → Sara (0.95) reads similar news as Ali!
    sim_scores = user_simi[user_idx]

    # Get the list of articles Ali has already clicked
    # e.g. user_clicks = [1, 1, 0, 0, 0]
    #                    Cric Fin Wea Pol Spo
    # → Ali already read Cricket & Finance
    user_clicks = user_item_matrix.iloc[user_idx]

    # Multiply similarity scores with user_item_matrix
    # to find articles that similar users have read
    # e.g. Sara(0.95) clicked Sports → Sports gets score 0.95
    #      John(0.02) clicked Weather → Weather gets only 0.02
    weighted_scores = sim_scores @ user_item_matrix

    # Set score to 0 for articles Ali already read
    # so we don't recommend them again
    # e.g. Cricket(1.95) → 0, Finance(1.95) → 0
    # Remaining: [0.00, 0.00, 0.02, 0.02, 0.95]
    weighted_scores[user_clicks == 1] = 0

    # Sort scores highest to lowest and pick top K positions
    # e.g. Sports is #1 with score 0.95 → index [4, 2, 3...]
    top_news_indices = weighted_scores.argsort()[::-1][:top_k]

    # Convert number indices back to original news IDs
    # e.g. index 4 → "N879" (Sports article)
    recommended_news_ids = item_encoder.inverse_transform(top_news_indices)

    # Filter the DataFrame and return only recommended articles
    # Final output:
    # news_id   title                      category
    # N879      Sports Weekly Highlights   Sports   ✅
    return df[df["news_id"].isin(recommended_news_ids)][
        ["news_id", "title", "category"]
    ]


# Hybrid Recommendation Function
# Combines BOTH content-based AND collaborative recommendations
# e.g. hybrid_reccomendation("U91836", "social security tips", merged_df)
def hybrid_reccomendation(user_id, title, df, top_n=5):

    # Clean the title — remove special characters
    # e.g. "Top 1 reason you shouldn't" → "Top 1 reason you shouldn t"
    title = re.sub(r"\W+", " ", title)

    # Make lowercase and remove extra spaces
    # e.g. "Top 1 reason..." → "top 1 reason you shouldn t hesitate..."
    title = title.lower().strip()

    # METHOD 1: Content-Based — find articles with similar topic/words
    # e.g. input: "social security" → returns:
    #   N5501  "Social security benefits guide"
    #   N3302  "Retirement planning tips"
    content_recs = content_base_rec(title)

    # METHOD 2: Collaborative — find articles that similar users read
    # e.g. input: "U91836" → returns:
    #   N4412  "Stock market update 2025"
    #   N7789  "Social security claim process"
    # If user_id is not found in dataset, skip collaborative filtering
    try:
        collab_recs = collaborative_base_rec(user_id, df)
    except ValueError:
        collab_recs = pd.DataFrame(columns=["news_id", "title", "category"])

    # Combine both lists into one:
    # pd.concat       → stack both lists together (may have 10 articles)
    # drop_duplicates → remove articles that appear in BOTH lists
    # reset_index     → renumber rows cleanly as 0, 1, 2, 3...
    # e.g. N7789 appears in both lists → keep it only once
    combined_recs = (
        pd.concat([content_recs, collab_recs]).drop_duplicates().reset_index(drop=True)
    )

    # Keep only top N recommendations
    # e.g. top_n=5 → return only first 5 articles from the combined list
    combined_recs = combined_recs.head(top_n)

    # Return the final recommended articles
    return combined_recs


@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []

    if request.method == "POST":
        user_id = request.form["user_id"]
        title = request.form["title"]

        recommendations = hybrid_reccomendation(user_id, title, merged_df).to_dict(
            orient="records"
        )

    return render_template("index.html", recommendations=recommendations)


if __name__ == "__main__":
    app.run(debug=True)
