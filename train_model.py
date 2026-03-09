import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# load dataset
data = pd.read_csv("dataset/tweets.csv")

X = data["text"]
y = data["emotion"]

# split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# model pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('classifier', MultinomialNB())
])

# train model
model.fit(X_train, y_train)

# save model
pickle.dump(model, open("model/mood_model.pkl", "wb"))

print("Model trained successfully!")