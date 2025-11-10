# Introduction to NLP

This repository contains introductory Natural Language Processing (NLP) projects.

## 1. Yelp Review Rating Prediction
- Predicts Yelp star ratings based on review text.
- Uses **TF-IDF** for feature extraction and **Multinomial Naive Bayes** for classification.
- Evaluated using accuracy, classification report, and confusion matrix.

## 2. SMS Spam Text Preprocessing
- Performs text cleaning (regex, stopword removal, stemming).
- Converts messages into numerical features using **CountVectorizer**.
- Prepares data for spam detection models.

## Libraries Used
- pandas  
- scikit-learn  
- nltk  
- matplotlib  
- seaborn

## How to Run
```bash
pip install -r requirements.txt
python yelp_sentiment_analysis.py
python spam_text_preprocessing.py
