from functools import lru_cache
from pathlib import Path
import nltk


@lru_cache(maxsize=1)
def ensure_nltk_resources():

    data_dir = (
        Path(__file__).resolve().parents[1]
        / "nltk_data"
    )

    if not data_dir.is_dir():
        raise RuntimeError(
            "Bundled NLTK data directory is missing."
        )

    path = str(data_dir)

    if path not in nltk.data.path:
        nltk.data.path.insert(0, path)

    resources = [
        "corpora/stopwords",
        "corpora/wordnet",
        "corpora/omw-1.4",
        "taggers/averaged_perceptron_tagger_eng"
    ]

    for resource in resources:

        try:
            nltk.data.find(resource)

        except LookupError:

            try:
                nltk.data.find(resource + ".zip")

            except LookupError:
                raise RuntimeError(
                    f"Missing NLTK resource: {resource}"
                )

    print("SpamLens NLTK resources ready.")
