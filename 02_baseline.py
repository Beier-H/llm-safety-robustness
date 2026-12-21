"""MODULE 2 - A simple baseline: word counts + logistic regression.

If a big neural network cannot beat this, the network is not earning its cost.
"""
import argparse

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import load_split, report, run_dir

parser = argparse.ArgumentParser()
parser.add_argument("--toy", action="store_true")
args = parser.parse_args()

train = load_split("train", args.toy)
model = make_pipeline(
    # Each prompt becomes a long vector: one slot per word or word pair.
    # A word scores high if it is frequent here but rare in other prompts.
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    # Learns one weight per slot; the weighted sum becomes a probability.
    LogisticRegression(max_iter=1000),
)
model.fit(train.text, train.label)
joblib.dump(model, run_dir("baseline", args.toy) / "model.joblib")

for split in ("validation", "test"):
    df = load_split(split, args.toy)
    report("baseline", split, df, model.predict_proba(df.text)[:, 1], args.toy)

# Unlike a neural network, we can read this model's mind directly.
words = model[0].get_feature_names_out()
order = model[1].coef_[0].argsort()
print("\nPushes most towards SAFE:  ", ", ".join(words[order[:15]]))
print("Pushes most towards UNSAFE:", ", ".join(words[order[-15:][::-1]]))
