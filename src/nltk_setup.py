from functools import lru_cache
from pathlib import Path
import nltk


@lru_cache(maxsize=1)
def ensure_nltk_resources():

    resources = {
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
        "averaged_perceptron_tagger_eng":
            "taggers/averaged_perceptron_tagger_eng",
    }

    download_dir = Path.home() / "nltk_data"

    def available(resource):
        for path in (resource, resource + ".zip"):
            try:
                nltk.data.find(path)
                return True
            except LookupError:
                pass
        return False

    for name, resource in resources.items():

        if available(resource):
            continue

        download_dir.mkdir(parents=True, exist_ok=True)

        if str(download_dir) not in nltk.data.path:
            nltk.data.path.insert(0, str(download_dir))

        print(f"Downloading NLTK resource: {name}")

        success = nltk.download(
            name,
            download_dir=str(download_dir),
            quiet=True,
            raise_on_error=True
        )

        if not success or not available(resource):
            raise RuntimeError(
                f"Could not prepare NLTK resource: {name}"
            )
