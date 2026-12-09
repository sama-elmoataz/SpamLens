from functools import lru_cache
from pathlib import Path
import os
import tempfile
import zipfile
import nltk


@lru_cache(maxsize=1)
def ensure_nltk_resources():

    root = Path(__file__).resolve().parents[1]
    bundle = root / "app_assets" / "nltk_bundle.zip"

    if not bundle.is_file():
        raise RuntimeError("SpamLens NLTK bundle is missing.")

    data_dir = Path(
        tempfile.mkdtemp(prefix="spamlens_nltk_")
    )

    # Extract the main bundle
    with zipfile.ZipFile(bundle, "r") as archive:
        archive.extractall(data_dir)

    print("Main NLTK bundle extracted.", flush=True)

    # Extract nested corpus archives
    for name in ["stopwords", "wordnet", "omw-1.4"]:

        corpus_dir = data_dir / "corpora"
        zip_path = corpus_dir / (name + ".zip")

        if zip_path.is_file():

            with zipfile.ZipFile(zip_path, "r") as archive:
                archive.extractall(corpus_dir)

            zip_path.unlink()

            print(
                f"{name}: extracted to directory",
                flush=True
            )

    # Secure all extracted resources
    if os.name == "posix":

        data_dir.chmod(0o700)

        for path in data_dir.rglob("*"):

            if path.is_dir():
                path.chmod(0o700)

            elif path.is_file():
                path.chmod(0o600)

        print("Linux permissions secured.", flush=True)

    # Verify required files
    required_files = [
        "corpora/stopwords/english",
        "corpora/wordnet/index.noun",
        "corpora/wordnet/data.noun"
    ]

    for relative_path in required_files:

        path = data_dir / relative_path

        if not path.is_file():
            raise RuntimeError(
                f"Missing NLTK file: {relative_path}"
            )

        print(f"Verified: {relative_path}", flush=True)

    nltk.data.path[:] = [str(data_dir)]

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
