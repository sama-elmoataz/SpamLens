from functools import lru_cache
from pathlib import Path
import tempfile
import zipfile
import nltk


@lru_cache(maxsize=1)
def ensure_nltk_resources():

    root = Path(__file__).resolve().parents[1]

    bundle = root / "app_assets" / "nltk_bundle.zip"

    if not bundle.is_file():
        raise RuntimeError(
            "SpamLens NLTK bundle is missing."
        )

    data_dir = Path(
        tempfile.mkdtemp(prefix="spamlens_nltk_")
    )

    with zipfile.ZipFile(bundle, "r") as archive:
        archive.extractall(data_dir)

    english = (
        data_dir / "corpora" / "stopwords" / "english"
    )

    if not english.is_file():
        raise RuntimeError(
            "English stopwords missing after extraction."
        )

    nltk.data.path[:] = [str(data_dir)]

    print("NLTK bundle extracted successfully.", flush=True)
    print("NLTK data path:", data_dir, flush=True)
    print("English stopwords file exists:", 
          english.is_file(), flush=True)

    from nltk.corpus import stopwords, wordnet
    from nltk.stem import WordNetLemmatizer
    from nltk import pos_tag

    words = stopwords.words("english")
    print("Stopwords loaded:", len(words), flush=True)

    wordnet.synsets("email")
    print("WordNet: READY", flush=True)

    WordNetLemmatizer().lemmatize("emails")
    print("Lemmatizer: READY", flush=True)

    pos_tag(["This", "is", "an", "email"])
    print("POS tagger: READY", flush=True)

    print("SpamLens NLTK setup: PASSED", flush=True)
