# 📰 NewsFlow

NewsFlow is a simple hybrid news recommendation system built with Flask.  
It recommends relevant news articles using content-based filtering, collaborative filtering, and a hybrid approach.

---

## ✨ Features

- 🔍 Content-based news recommendations using TF-IDF
- 👥 Collaborative filtering based on user reading behavior
- 🔗 Hybrid recommendation combining both methods
- ⬇️ Automatic dataset download from Google Drive
- 🧠 Cosine similarity for relevance scoring
- 🌐 Simple Flask web interface
- 🛡️ Handles unseen users gracefully
- ⚡ Lightweight and easy to extend

---

## 🧩 Recommendation Methods

### 📄 Content-Based Filtering

- Analyzes article content and user input title
- Uses TF-IDF vectorization (unigrams + bigrams)
- Finds similar articles using cosine similarity

### 👤 Collaborative Filtering

- Uses user click history
- Builds a user–item interaction matrix
- Recommends articles read by similar users

### 🔀 Hybrid Recommendation

- Combines content-based and collaborative results
- Removes duplicate articles
- Returns the top relevant recommendations

---

## 🛠️ Tech Stack

- Python
- Flask
- Pandas
- Scikit-learn
- HTML (Jinja Templates)

---

## ⚙️ How It Works

1. Dataset is downloaded automatically if not present
2. News articles are vectorized using TF-IDF
3. User and article IDs are encoded
4. Similarity scores are calculated
5. Hybrid recommendations are generated
6. Results are displayed via Flask UI

---

## ▶️ Running the App

```bash
pip install -r requirements.txt
python app.py
```
