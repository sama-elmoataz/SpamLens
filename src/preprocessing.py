"""Exact preprocessing from notebook 2, with trace for the UI."""
import re
import html
from functools import lru_cache
from nltk.tokenize import TreebankWordTokenizer
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag

@lru_cache(maxsize=1)
def tools():
    return (TreebankWordTokenizer(), PorterStemmer(), WordNetLemmatizer(), set(stopwords.words('english')) - {'no','not','nor'})

def clean_text(text):
    text = html.unescape(str(text).lower())
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\b[\w.+-]+@[\w.-]+\.\w+\b', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def get_wordnet_pos(tag):
    return {'J':wordnet.ADJ, 'V':wordnet.VERB, 'N':wordnet.NOUN, 'R':wordnet.ADV}.get(tag[:1], wordnet.NOUN)

def preprocess(subject='', body=''):
    tokenizer, stemmer, lemma, stop_words = tools()
    raw = (str(subject)+' '+str(body)).strip()
    cleaned = clean_text(raw)
    tokens = tokenizer.tokenize(cleaned)
    filtered = [t for t in tokens if t not in stop_words]
    stems = [stemmer.stem(t) for t in filtered]
    tags = pos_tag(filtered) if filtered else []
    lemmas = [lemma.lemmatize(w, pos=get_wordnet_pos(t)) for w,t in tags]
    return {'raw':raw, 'cleaned':cleaned, 'tokens':tokens, 'filtered':filtered,
            'removed':[t for t in tokens if t in stop_words], 'tags':tags,
            'clean':' '.join(filtered), 'stemmed':' '.join(stems), 'lemmatized':' '.join(lemmas)}
