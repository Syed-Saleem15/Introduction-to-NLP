import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
data = pd.read_csv(r"C:\Users\PC\Documents\1CRR2CS199_Syed Saleem\Introduction to NLP\yelp.csv")
print(" Dataset Loaded Successfully!\n")
print(data.head())
data.dropna(subset=['text', 'stars'], inplace=True)
data['stars'] = data['stars'].astype(int)

X = data['text']
y = data['stars']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
model = MultinomialNB()
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)

print("\n--- Model Evaluation ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap='viridis', fmt='d')
plt.title("Confusion Matrix - Yelp Rating Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
