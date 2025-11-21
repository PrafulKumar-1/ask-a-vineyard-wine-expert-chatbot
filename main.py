import nltk
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data (only needs to be done once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Sample knowledge base (replace with a larger, more comprehensive dataset)
knowledge_base = [
    "Wine is an alcoholic beverage made from fermented grapes.",
    "Red wine is typically made from dark-colored grape varieties.",
    "White wine can be made from green or black grapes.",
    "Rosé wine gets its pink color from limited contact with red grape skins.",
    "Tannins are a natural preservative found in grape skins, seeds, and stems.",
    "Acidity is a key component of wine, contributing to its crispness and balance.",
    "Aroma refers to the smells that come directly from the grape.",
    "Bouquet refers to the smells that develop during fermentation and aging.",
    "Cabernet Sauvignon is a popular red grape variety known for its bold tannins and black fruit flavors.",
    "Chardonnay is a popular white grape variety known for its versatility and buttery notes.",
    "Pinot Noir is a delicate red grape variety known for its earthy and red fruit flavors.",
    "Sauvignon Blanc is a crisp white grape variety known for its grassy and citrusy aromas.",
    "Merlot is a red grape variety known for its soft tannins and red fruit flavors.",
    "Riesling is a aromatic white grape variety known for its high acidity and floral aromas.",
    "The ideal serving temperature for red wine is between 60-65°F.",
    "The ideal serving temperature for white wine is between 45-55°F.",
    "Decanting red wine can help to soften tannins and release aromas.",
    "Wine pairing involves matching the flavors of wine with the flavors of food.",
    "Terroir refers to the environmental factors that affect a crop's phenotype.",
    "Viticulture is the science, production, and study of grapes.",
    "Oenology is the study of wine and winemaking."
]

def chatbot_response(user_input):
    """Generates a response to the user's input based on the knowledge base."""
    user_input = user_input.lower()
    sentences = nltk.sent_tokenize(" ".join(knowledge_base))

    # Add user input to the sentences for similarity comparison
    sentences.append(user_input)

    tfidf_vectorizer = TfidfVectorizer()
    tfidf_matrix = tfidf_vectorizer.fit_transform(sentences)

    # Calculate cosine similarity between user input and all sentences
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])

    # Find the index of the most similar sentence
    idx = similarity_scores.argsort()[0][-1]
    flat = similarity_scores.flatten()
    flat.sort()
    req_tfidf = flat[-1]

    if req_tfidf == 0:
        return "I am sorry, I don't understand. Please ask something related to wine."
    else:
        return sentences[idx]

# Example usage (without user input)
user_query = "What is Cabernet Sauvignon?"
response = chatbot_response(user_query)
print(f"User Query: {user_query}")
print(f"Chatbot Response: {response}")

user_query = "Tell me about white wine."
response = chatbot_response(user_query)
print(f"User Query: {user_query}")
print(f"Chatbot Response: {response}")

user_query = "How to make beer?"
response = chatbot_response(user_query)
print(f"User Query: {user_query}")
print(f"Chatbot Response: {response}")