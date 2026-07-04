import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')

faq = pd.read_csv("faq.csv", on_bad_lines="skip")
faq = faq.dropna(subset=["question", "answer"])

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))

    tokens = word_tokenize(text)

    words = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and word.isalpha()
    ]

    return " ".join(words)

faq["processed"] = faq["question"].apply(preprocess)

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(faq["processed"])

print("FAQ Chatbot Ready")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    processed_input = preprocess(user_input)
    user_vector = vectorizer.transform([processed_input])

    similarity = cosine_similarity(user_vector, faq_vectors)
    best_match = similarity.argmax()
    score = similarity[0][best_match]

    if score > 0.25:
        print("Bot:", faq.iloc[best_match]["answer"])
    else:
        print("Bot: I couldn't find a relevant answer.")