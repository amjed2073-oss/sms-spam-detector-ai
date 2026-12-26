# SMS Spam and Scam Detector

A machine learning model that classifies English SMS messages as spam or ham.

## How it works
TF-IDF turns each message into numbers, then Logistic Regression classifies it.
Data: the public SMS Spam Collection.

## Results (1,034 unseen messages)
| Metric | Value |
|---|---|
| Accuracy | 97.7% |
| Spam precision | 90.2% |
| Spam recall | 91.6% |

## Usage
    pip install -r requirements.txt
    python spam_detector.py "You won a free prize, call now"

## Limitations
English only, and trained on older SMS data.
