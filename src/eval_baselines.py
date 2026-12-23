"""Rule-based baselines for the line-level sentence splitting task, scored fairly.

The task: given a line of running text, decide whether a sentence ends inside it.
Following the notebooks, the *positive* class is a "continuation": a line with no
sentence end, i.e. without the ``<EOS>`` marker.

NLTK and spaCy need to see what follows, so each line is split together with the next
one. There are two ways to turn that split into a prediction:

* ``pair``: continuation if the *whole pair* is one sentence. This is what
  ``main_NLTK_SPACY.ipynb`` does. It punishes the splitter whenever the sentence goes on
  from line 1 and ends correctly in line 2.
* ``line``: continuation if no predicted boundary falls *inside the first line*. This
  answers the same question the trained models are asked, so the scores are comparable.

Usage (from the repository root):
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    python -m spacy download it_core_news_sm
    python src/eval_baselines.py                 # both languages, dev and test
    python src/eval_baselines.py --no-spacy      # NLTK only, a few seconds
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nltk
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
EOS = "<EOS>"
LANGS = {
    "eng": {"punkt": "english", "spacy": "en_core_web_sm"},
    "ita": {"punkt": "italian", "spacy": "it_core_news_sm"},
}


def load_lines(lang: str, split: str) -> list[str]:
    """Non-empty lines of every treebank of a language, in a fixed order."""
    files = sorted((ROOT / "data" / lang).glob(f"*-{split}.sent_split"))
    if not files:
        raise SystemExit(f"No '{split}' files in {ROOT / 'data' / lang}")
    lines: list[str] = []
    for path in files:
        lines += [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return lines


def clean(line: str) -> str:
    return line.replace(EOS, "").strip()


def nltk_boundaries(lang: str):
    tokenizer = nltk.tokenize.PunktTokenizer(LANGS[lang]["punkt"])

    def run(texts):
        for text in texts:
            yield [end for _, end in tokenizer.span_tokenize(text)]

    return run


def spacy_boundaries(lang: str):
    import spacy

    nlp = spacy.load(LANGS[lang]["spacy"], exclude=["ner", "lemmatizer", "attribute_ruler"])

    def run(texts):
        for doc in nlp.pipe(texts, batch_size=256):
            yield [sent.end_char for sent in doc.sents]

    return run


def score(gold: list[int], pred: list[int]) -> dict[str, float]:
    p, r, f, _ = precision_recall_fscore_support(gold, pred, average="binary", zero_division=0)
    return {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f), 4)}


def evaluate(lang: str, split: str, boundaries) -> dict:
    lines = load_lines(lang, split)
    first = [clean(a) for a in lines[:-1]]
    texts = [f"{a} {clean(b)}" for a, b in zip(first, lines[1:])]
    gold = [int(EOS not in a) for a in lines[:-1]]

    by_pair, by_line = [], []
    for head, ends in zip(first, boundaries(texts)):
        by_pair.append(int(len(ends) == 1))
        by_line.append(int(not any(end <= len(head) for end in ends)))
    return {"lines": len(gold), "continuations": sum(gold), "pair": score(gold, by_pair), "line": score(gold, by_line)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score NLTK and spaCy on the sentence splitting task.")
    parser.add_argument("--splits", nargs="+", default=["dev", "test"], choices=["dev", "test"])
    parser.add_argument("--no-spacy", action="store_true", help="skip spaCy (no models to download)")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "baselines.json")
    args = parser.parse_args()

    nltk.download("punkt_tab", quiet=True)
    systems = {"NLTK": nltk_boundaries} if args.no_spacy else {"NLTK": nltk_boundaries, "spaCy": spacy_boundaries}

    results: dict = {}
    print(f"{'lang':5}{'split':6}{'system':8}{'criterion':11}{'P':>8}{'R':>8}{'F1':>8}")
    for lang in LANGS:
        for name, build in systems.items():
            boundaries = build(lang)
            for split in args.splits:
                res = evaluate(lang, split, boundaries)
                results.setdefault(lang, {}).setdefault(split, {})[name] = res
                for criterion in ("pair", "line"):
                    s = res[criterion]
                    print(f"{lang:5}{split:6}{name:8}{criterion:11}{s['precision']:8.4f}{s['recall']:8.4f}{s['f1']:8.4f}")

    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")


if __name__ == "__main__":
    main()
