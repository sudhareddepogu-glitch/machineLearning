# Email Spam Detection using Machine Learning

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Dataset (included in code)
data = {
    "text": [
        "Win a free lottery ticket now",
        "Congratulations you won a prize",
        "Click here to get free money",
        "Limited offer buy now",
        "Hello how are you",
        "Let's meet tomorrow for class",
        "Project submission is tomorrow",
        "Can we discuss the assignment",
        "You have won cash reward",
        "Free entry in competition"
    ],
    "label": [1,1,1,1,0,0,0,0,1,1]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df["text"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

test_email = ["Congratulations you won free money"]
test_vector = vectorizer.transform(test_email)
print("Prediction:", "SPAM" if model.predict(test_vector)[0] == 1 else "HAM")
