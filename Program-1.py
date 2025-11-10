import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
nltk.download('stopwords')
data = pd.read_csv(r"C:\Users\PC\Documents\1CRR2CS199_Syed Saleem\Introduction to NLP\spam.csv", encoding='latin-1')
print("Dataset Loaded Successfully!\n")
print(data.head())
if 'v1' in data.columns and 'v2' in data.columns:
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']
ps = PorterStemmer()
corpus = []

for msg in data['message']:
    msg = re.sub('[^a-zA-Z]', ' ', msg)
    msg = msg.lower()
    msg = msg.split()
    msg = [ps.stem(word) for word in msg if word not in stopwords.words('english')]
    corpus.append(' '.join(msg))
cv = CountVectorizer(max_features=2500)
X = cv.fit_transform(corpus).toarray()
y = data['label']

print("\nText Preprocessing Completed Successfully!")
print("Shape of feature matrix:", X.shape)

print("\nSample cleaned messages:\n")
print(corpus[:5])
