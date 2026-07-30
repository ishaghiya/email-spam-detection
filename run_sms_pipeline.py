import json
import os
import sys
import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
from wordcloud import WordCloud

# Download required NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

print("--- Step 1: Loading Dataset ---")
df = pd.read_csv('spam.csv', encoding='latin-1')
print(f"Original shape: {df.shape}")

# Data Cleaning
df = df.dropna(how='all', axis=1) # drop unused columns if any
df = df.iloc[:, :2]
df.columns = ['label', 'text']
print("Cleaned Dataset Head:")
print(df.head())

# Label Encoding
df['target'] = df['label'].map({'ham': 0, 'spam': 1})
print("\nLabel Distribution:")
print(df['label'].value_counts())

# Exploratory Feature Extraction
df['num_characters'] = df['text'].apply(len)
df['num_words'] = df['text'].apply(lambda x: len(nltk.word_tokenize(x)))
df['num_sentences'] = df['text'].apply(lambda x: len(nltk.sent_tokenize(x)))

print("\nSummary Statistics (Ham vs Spam):")
print(df.groupby('label')[['num_characters', 'num_words', 'num_sentences']].describe())

# Text Preprocessing Function
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    
    # Keep alphanumeric tokens
    tokens = [i for i in tokens if i.isalnum()]
    
    # Remove stopwords and punctuation
    tokens = [i for i in tokens if i not in stop_words and i not in string.punctuation]
    
    # Apply stemming
    tokens = [ps.stem(i) for i in tokens]
    
    return " ".join(tokens)

print("\n--- Step 2: Preprocessing Text ---")
df['transformed_text'] = df['text'].apply(transform_text)
print("Sample Preprocessed Text:")
for orig, trans in zip(df['text'].head(3), df['transformed_text'].head(3)):
    print(f"Original:   {orig}")
    print(f"Processed:  {trans}\n")

print("--- Generating WordCloud Visualizations ---")
wc = WordCloud(width=500, height=500, min_font_size=10, background_color='white')
spam_wc = wc.generate(df[df['target'] == 1]['transformed_text'].str.cat(sep=" "))
ham_wc = wc.generate(df[df['target'] == 0]['transformed_text'].str.cat(sep=" "))
print("Spam and Ham WordClouds generated successfully!")

# Vectorization
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['transformed_text']).toarray()
y = df['target'].values

print(f"Feature Matrix Shape: {X.shape}")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Model Building and Evaluation
models = {
    'Multinomial Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Support Vector Classifier': SVC(kernel='sigmoid', gamma=1.0),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42)
}

results = []

print("\n--- Step 3: Model Evaluation ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1
    })
    
    print(f"\n{name}:")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1 Score : {f1:.4f}")

results_df = pd.DataFrame(results).sort_values(by='Precision', ascending=False)
print("\n--- Model Comparison Table ---")
print(results_df.to_string(index=False))

# Best Model: Multinomial Naive Bayes
best_model = MultinomialNB()
best_model.fit(X_train, y_train)

def predict_sms(msg):
    processed = transform_text(msg)
    vec = tfidf.transform([processed]).toarray()
    pred = best_model.predict(vec)[0]
    prob = best_model.predict_proba(vec)[0]
    label = "SPAM" if pred == 1 else "HAM (Legitimate)"
    confidence = prob[pred] * 100
    return label, confidence

print("\n--- Step 4: Testing Custom Predictions ---")
test_messages = [
    "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
    "Hey, are we still meeting for dinner tonight at 7pm?",
    "URGENT! You have 1 new message. Call 09066597152 now!",
    "Can you please send me the project report when you finish it?"
]

for msg in test_messages:
    lbl, conf = predict_sms(msg)
    print(f"Message: '{msg}'")
    print(f"Result : {lbl} ({conf:.2f}% confidence)\n")

# Now generate notebook src/sms1.ipynb
cells = []

def add_markdown(source):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")]
    })

def add_code(source):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")]
    })

add_markdown("""# 📱 SMS Spam Detection Classifier

This notebook builds an end-to-end Machine Learning model to detect whether an incoming SMS message is **Ham** (Legitimate) or **Spam**.

### Workflow:
1. **Data Loading & Cleaning**: Load `spam.csv`, clean columns, encode target variable.
2. **Exploratory Data Analysis (EDA)**: Character, word, and sentence length statistics.
3. **Text Preprocessing**: Lowercasing, tokenization, removing stopwords/punctuation, stemming.
4. **Word Cloud Visualizations**: Visualizing top keywords in Spam vs Ham messages using `wordcloud`.
5. **Feature Extraction**: TF-IDF Vectorization.
6. **Model Evaluation**: Compare Naive Bayes, Logistic Regression, Support Vector Classifier, and Random Forest.
7. **Prediction System**: Infer spam status for custom input messages.""")

add_code("""import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Download NLTK datasets
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)""")

add_markdown("## 1. Data Loading & Cleaning")

add_code("""# Locate dataset path
csv_path = 'spam.csv' if os.path.exists('spam.csv') else '../spam.csv'
df = pd.read_csv(csv_path, encoding='latin-1')

# Drop unused columns and rename
df = df.iloc[:, :2]
df.columns = ['label', 'text']

# Target encoding: ham -> 0, spam -> 1
df['target'] = df['label'].map({'ham': 0, 'spam': 1})

print("Dataset Shape:", df.shape)
print("\\nLabel Counts:")
print(df['label'].value_counts())
df.head()""")

add_markdown("## 2. Exploratory Data Analysis (EDA)")

add_code("""# Feature engineering for length statistics
df['num_characters'] = df['text'].apply(len)
df['num_words'] = df['text'].apply(lambda x: len(nltk.word_tokenize(x)))
df['num_sentences'] = df['text'].apply(lambda x: len(nltk.sent_tokenize(x)))

# Summary statistics for Ham vs Spam
df.groupby('label')[['num_characters', 'num_words', 'num_sentences']].describe()""")

add_code("""# Visualizing distributions
plt.figure(figsize=(12, 5))
sns.histplot(data=df, x='num_characters', hue='label', kde=True, bins=50)
plt.title('Character Count Distribution: Ham vs Spam')
plt.xlabel('Number of Characters')
plt.ylabel('Frequency')
plt.show()""")

add_markdown("## 3. Text Preprocessing")

add_code("""ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    
    # Filter alphanumeric
    tokens = [i for i in tokens if i.isalnum()]
    
    # Remove stopwords and punctuation
    tokens = [i for i in tokens if i not in stop_words and i not in string.punctuation]
    
    # Apply stemming
    tokens = [ps.stem(i) for i in tokens]
    
    return " ".join(tokens)

# Preprocess dataset
df['transformed_text'] = df['text'].apply(transform_text)
df[['text', 'transformed_text']].head()""")

add_markdown("## 4. Word Cloud Visualizations & Top Words Analysis")

add_code("""# Initialize WordCloud generator
wc = WordCloud(width=500, height=500, min_font_size=10, background_color='white')

# Generate WordCloud for Spam messages
spam_wc = wc.generate(df[df['target'] == 1]['transformed_text'].str.cat(sep=" "))

# Generate WordCloud for Ham messages
ham_wc = wc.generate(df[df['target'] == 0]['transformed_text'].str.cat(sep=" "))

# Plot WordClouds
plt.figure(figsize=(15, 6))

plt.subplot(1, 2, 1)
plt.imshow(spam_wc)
plt.title('Spam Messages WordCloud', fontsize=16)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(ham_wc)
plt.title('Ham Messages WordCloud', fontsize=16)
plt.axis('off')

plt.tight_layout()
plt.show()""")

add_code("""spam_corpus = []
for msg in df[df['target'] == 1]['transformed_text'].tolist():
    for word in msg.split():
        spam_corpus.append(word)""")

add_code("""len(spam_corpus)""")

add_code("""from collections import Counter
pd.DataFrame(Counter(spam_corpus).most_common(30))""")

add_code("""ham_corpus = []
for msg in df[df['target'] == 0]['transformed_text'].tolist():
    for word in msg.split():
        ham_corpus.append(word)""")

add_code("""len(ham_corpus)""")

add_code("""pd.DataFrame(Counter(ham_corpus).most_common(30))""")

add_markdown("## 5. Vectorization & Model Training")

add_code("""# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['transformed_text']).toarray()
X.shape""")

add_code("""y = df['target'].values""")

add_code("""y""")

add_code("""from sklearn.model_selection import train_test_split""")

add_code("""X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=2)""")

add_code("""from sklearn.naive_bayes import GaussianNB,MultinomialNB,BernoulliNB
from sklearn.metrics import accuracy_score,confusion_matrix,precision_score""")

add_code("""gnb = GaussianNB()
mnb = MultinomialNB()
bnb = BernoulliNB()""")

add_code("""gnb.fit(X_train, y_train)
y_pred1 = gnb.predict(X_test)
print("--- GaussianNB ---")
print("Accuracy:", accuracy_score(y_test, y_pred1))
print("Confusion Matrix:\\n", confusion_matrix(y_test, y_pred1))
print("Precision:", precision_score(y_test, y_pred1))""")

add_code("""mnb.fit(X_train, y_train)
y_pred2 = mnb.predict(X_test)
print("--- MultinomialNB ---")
print("Accuracy:", accuracy_score(y_test, y_pred2))
print("Confusion Matrix:\\n", confusion_matrix(y_test, y_pred2))
print("Precision:", precision_score(y_test, y_pred2))""")

add_code("""bnb.fit(X_train, y_train)
y_pred3 = bnb.predict(X_test)
print("--- BernoulliNB ---")
print("Accuracy:", accuracy_score(y_test, y_pred3))
print("Confusion Matrix:\\n", confusion_matrix(y_test, y_pred3))
print("Precision:", precision_score(y_test, y_pred3))""")

add_code("""# Compare Multiple ML Models
models = {
    'Multinomial Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Support Vector Classifier': SVC(kernel='sigmoid', gamma=1.0),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results).sort_values(by='Precision', ascending=False)
results_df""")

add_markdown("## 6. Best Model Evaluation & Confusion Matrix")

add_code("""# Train best model (Multinomial Naive Bayes)
best_model = MultinomialNB()
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Multinomial Naive Bayes')
plt.show()

print("Classification Report:\\n", classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))""")

add_markdown("## 7. Custom Predictor")

add_code("""def predict_sms(msg):
    processed = transform_text(msg)
    vec = tfidf.transform([processed]).toarray()
    pred = best_model.predict(vec)[0]
    prob = best_model.predict_proba(vec)[0]
    
    label = "SPAM [ALERT]" if pred == 1 else "HAM [Legitimate]"
    confidence = prob[pred] * 100
    print(f"Message: '{msg}'")
    print(f"Prediction: {label} ({confidence:.2f}% confidence)\\n")

# Test custom messages
test_messages = [
    "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! Call 09061701461 now!",
    "Hey mate, are we still meeting for coffee today at 4 PM?",
    "URGENT! Your mobile number has won £2,000 cash. Claim now by calling 08712460324!",
    "Could you please forward the meeting notes when you have time?"
]

for msg in test_messages:
    predict_sms(msg)""")

notebook_json = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

target_nb_path = os.path.join('src', 'sms1.ipynb')
with open(target_nb_path, 'w', encoding='utf-8') as f:
    json.dump(notebook_json, f, indent=1)

print(f"\nNotebook {target_nb_path} updated successfully!")




