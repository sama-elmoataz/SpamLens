import nltk
for name in ['stopwords','wordnet','omw-1.4','averaged_perceptron_tagger_eng']:
    if not nltk.download(name, raise_on_error=True):
        raise RuntimeError(f'Could not download {name}')
print('NLTK resources ready.')
