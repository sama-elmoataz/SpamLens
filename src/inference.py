"""Inference only. Never fit a new vectorizer for user predictions."""
from pathlib import Path
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / 'data' / 'features'
ASSETS = ROOT / 'app_assets'
REPS = {'clean':'Clean text', 'stemmed':'Porter stemming', 'lemmatized':'WordNet lemmatization'}

@lru_cache(maxsize=9)
def artifact(kind, rep):
    if rep not in REPS or kind not in ('spam_classifier','vectorizer','kmeans'):
        raise ValueError('Unknown artifact')
    path = FEATURES / f'{kind}_{rep}.joblib'
    if not path.exists():
        raise FileNotFoundError(f'Missing {path.relative_to(ROOT)}. Copy the trusted trained artifacts from your project.')
    return joblib.load(path)

def top_features(vec, x, limit=20):
    names = vec.get_feature_names_out()
    coo = x.tocoo()
    df = pd.DataFrame({'Feature': names[coo.col], 'TF-IDF':coo.data})
    return df.sort_values('TF-IDF',ascending=False).head(limit).reset_index(drop=True)

def predict_preprocessed(text, rep):
    pipe = artifact('spam_classifier',rep)
    vec, knn = pipe.named_steps['tfidf'], pipe.named_steps['knn']
    x = vec.transform([text])
    if x.nnz == 0:
        return {'prediction':'Insufficient evidence','nnz':0,'features':top_features(vec,x),'dimensions':x.shape[1]}
    distances, indices = knn.kneighbors(x)
    # sklearn stores encoded labels for the training rows. Decode with classes_.
    labels = knn.classes_[np.asarray(knn._y)[indices[0]].astype(int)]
    similarities = np.clip(1-distances[0],0,1)
    votes = int(np.sum(labels == 1))
    if np.max(similarities) <= 1e-12:
        pred = 'Insufficient evidence'
    else:
        pred = 'Spam' if int(pipe.predict([text])[0]) == 1 else 'Ham'
    neighbors = pd.DataFrame({'Neighbor':np.arange(1,len(labels)+1), 'Training position':indices[0],
                              'Label':np.where(labels==1,'Spam','Ham'), 'Cosine similarity':similarities})
    return {'prediction':pred,'nnz':x.nnz,'dimensions':x.shape[1],'features':top_features(vec,x),
            'neighbors':neighbors,'spam_votes':votes,'k':len(labels),'max_similarity':float(similarities.max())}

def patterns(text, rep='lemmatized', limit=3):
    vec = artifact('vectorizer',rep); km = artifact('kmeans',rep)
    x = vec.transform([text])
    if x.nnz == 0: return None
    sim = cosine_similarity(x,km.cluster_centers_)[0]
    if sim.max() <= 1e-12: return None
    order = np.argsort(-sim)[:limit]
    return pd.DataFrame({'Cluster':order,'Cosine similarity':sim[order]}), int(km.predict(x)[0])

def pairwise(texts,rep):
    vec = artifact('vectorizer',rep); x = vec.transform(texts)
    valid = np.asarray(x.getnnz(axis=1)>0)
    sim = cosine_similarity(x); sim[~valid,:] = np.nan; sim[:,~valid] = np.nan
    return vec,x,sim,valid

def contributions(vec,x,i,j):
    return top_features(vec,x[i].multiply(x[j]),limit=10000).rename(columns={'TF-IDF':'Contribution'})

def extra_measures(a,b):
    s,t=set(a.split()),set(b.split()); union=s|t
    j=len(s&t)/len(union) if union else np.nan
    if not s or not t: return {'Jaccard':j,'Count cosine':np.nan,'Count Euclidean':np.nan}
    cv=CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
    x=cv.fit_transform([a,b]); d=x[0]-x[1]
    return {'Jaccard':j,'Count cosine':float(cosine_similarity(x)[0,1]),'Count Euclidean':float(np.sqrt(d.multiply(d).sum()))}
