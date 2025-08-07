import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['label', 'text'])


df['label'] = df['label'].map({'ham': 0, 'spam': 1})


stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


def preprocess(text):
    text = text.lower() 
    text = text.translate(str.maketrans('', '', string.punctuation)) 
    tokens = nltk.word_tokenize(text)  
    tokens = [
        lemmatizer.lemmatize(stemmer.stem(word)) 
        for word in tokens 
        if word not in stop_words
    ]  
    return ' '.join(tokens)


df['cleaned_text'] = df['text'].apply(preprocess)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['label']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("✅ Evaluation Metrics:")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
