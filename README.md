# Does the sentence end here?

**Sentence splitting in English and Italian: a feed-forward network, a BiLSTM and DistilBERT against NLTK and spaCy.**

Running text is wrapped at about 80 columns. For every line the model says whether a sentence ends in it or simply carries on:

```text
President Bush on Tuesday nominated two individuals to replace retiring jurists   → goes on
on federal courts in the Washington area.<EOS> Bush nominated Jennifer M. Anderson → ends here
```

![F1 on the dev split, with fair baselines](docs/fair-baselines.png)

## The lesson of this repository

In the first version the two libraries looked beaten: F1 0.53 in English for both, below every trained model. The comparison was unfair. NLTK and spaCy received two lines at a time, and "carries on" was accepted only if they found **one sentence in the whole pair**: every time the sentence went on and then ended correctly on the second line, it counted as a mistake.

Asking them the same question as the networks (*is there an end inside the first line?*) changes the ranking. DistilBERT stays first; both libraries overtake the two networks trained from scratch, in both languages, with no training at all.

## Results

F1 on the class "the line carries on".

| | English, dev | English, test | Italian, dev | Italian, test |
|:--|--:|--:|--:|--:|
| **DistilBERT multilingual** | **0.963** | n/a | **0.996** | n/a |
| spaCy, small models | 0.849 | 0.884 | 0.964 | 0.937 |
| NLTK Punkt | 0.836 | 0.872 | 0.945 | 0.962 |
| BiLSTM + 7 hand-made features | 0.705 | n/a | 0.786 | n/a |
| Feed-forward + 5 hand-made features | 0.628 | n/a | 0.668 | n/a |

The trained models were chosen *and* scored on dev, so their numbers are slightly optimistic; they were never run on test and their weights are not here. The feed-forward network also gets a hint it would not have in real use: whether the previous line *really* ended a sentence. Retraining without the hint and scoring on test is the next thing to do.

## Run it

```bash
git clone https://github.com/MashaUP/MNLP_Exercise_SentenceSplitter.git
cd MNLP_Exercise_SentenceSplitter
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download it_core_news_sm

python src/eval_baselines.py     # the two libraries, dev and test, about 20 seconds
```

The networks live in notebooks, to be opened from `src/`:

| Notebook | Model |
|:--|:--|
| [`main_FFNN.ipynb`](src/main_FFNN.ipynb) | Bag of words of the line plus length and context features |
| [`main_LSTM.ipynb`](src/main_LSTM.ipynb) | Word embeddings, BiLSTM and context features, with error analysis |
| [`main_transfer.ipynb`](src/main_transfer.ipynb) | `distilbert-base-multilingual-cased`, 4 epochs, 64 tokens |
| [`main_NLTK_SPACY.ipynb`](src/main_NLTK_SPACY.ipynb) | The original comparison, kept to show the difference |
| [`compare.ipynb`](src/compare.ipynb) | Bar charts from `outputs/metrics.json` |

## Data and licenses

The text comes from eight [Universal Dependencies](https://universaldependencies.org) treebanks. Their licenses apply to the files in `data/`, whatever the license of the code:

| Treebank | License |
|:--|:--|
| [English EWT](https://github.com/UniversalDependencies/UD_English-EWT) | CC BY-SA 4.0 |
| [English GUM](https://github.com/UniversalDependencies/UD_English-GUM) | CC BY-NC-SA 4.0 |
| [English PUD](https://github.com/UniversalDependencies/UD_English-PUD) | CC BY-SA 3.0 |
| [English ParTUT](https://github.com/UniversalDependencies/UD_English-ParTUT) | CC BY-NC-SA 4.0 |
| [Italian ISDT](https://github.com/UniversalDependencies/UD_Italian-ISDT) | CC BY-NC-SA 3.0 |
| [Italian MarkIT](https://github.com/UniversalDependencies/UD_Italian-MarkIT) | CC BY 4.0 |
| [Italian ParTUT](https://github.com/UniversalDependencies/UD_Italian-ParTUT) | CC BY-NC-SA 4.0 |
| [Italian VIT](https://github.com/UniversalDependencies/UD_Italian-VIT) | CC BY-NC-SA 3.0 |

Five of them exclude commercial use. The text was only re-wrapped and marked with `<EOS>`.

Exercise for the Multilingual Natural Language Processing course, Sapienza University of Rome, 2026. By [Andrea Masciarelli](https://github.com/MashaUP), code under the [MIT license](LICENSE).
