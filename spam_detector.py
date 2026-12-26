"""Detect spam and scam SMS messages with TF-IDF + Logistic Regression."""
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


def load_data():
    data = pd.read_csv(DATA, sep="\t", names=["label", "text"])
    return data.drop_duplicates()


def build_model():
    return make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )


def train():
    data = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        data.text, data.label, test_size=0.2, random_state=42, stratify=data.label)
    model = build_model().fit(x_train, y_train)
    return model, x_test, y_test


def explain(model, message, top=3):
    """Words that pushed the message towards spam."""
    vectorizer, classifier = model[0], model[1]
    weights = vectorizer.transform([message]).toarray()[0] * classifier.coef_[0]
    words = vectorizer.get_feature_names_out()
    return [str(words[i]) for i in weights.argsort()[::-1][:top] if weights[i] > 0]


def predict(model, message):
    spam_index = list(model.classes_).index("spam")
    score = model.predict_proba([message])[0][spam_index]
    return ("spam" if score >= 0.5 else "ham"), float(score)


if __name__ == "__main__":
    model, x_test, y_test = train()
    print(classification_report(y_test, model.predict(x_test), digits=3))
    for message in sys.argv[1:]:
        label, score = predict(model, message)
        print(f"{label} ({score:.0%}) - {message}")
        print("key words:", explain(model, message))
