# Sentiment-Analysis-of-Product-Reviews-


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import re


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


nltk.download('stopwords')


data = {
    'Review': [
        'This product is great!',
        'Worst purchase ever. Totally disappointed.',
        'It was okay, nothing special.',
        'Absolutely fantastic! Loved it.',
        'Terrible quality. Will not buy again.',
        'Just average, expected better.',
        'Very satisfied with this item.',
        'Do not waste your money on this.',
        'Exceeded my expectations!',
        'Neutral experience.'
    ],
    'Sentiment': ['positive', 'negative', 'neutral', 'positive', 'negative', 
                  'neutral', 'positive', 'negative', 'positive', 'neutral']
}

df = pd.DataFrame(data)



corpus = []
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

for review in df['Review']:
    review = re.sub('[^a-zA-Z]', ' ', review)  # Remove special characters
    review = review.lower().split()
    review = [stemmer.stem(word) for word in review if word not in stop_words]
    corpus.append(' '.join(review))


tfidf = TfidfVectorizer()
X = tfidf.fit_transform(corpus).toarray()
y = df['Sentiment']

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(y)  # 0=negative, 1=neutral, 2=positive


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)


model = MultinomialNB()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))


cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

