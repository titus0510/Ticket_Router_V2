"""Export the trained TF-IDF + LogisticRegression pipeline to JSON for the Worker."""
import json
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / "models/ticket_router_model.pkl")
tfidf, clf = model.named_steps["tfidf"], model.named_steps["classifier"]
assert len(clf.classes_) > 2, "Worker code assumes 3+ classes"

out = ROOT / "deploy/cloudflare/src/model.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({
    "ngram": list(tfidf.ngram_range),
    "sublinear": tfidf.sublinear_tf,
    "vocab": {t: int(i) for t, i in tfidf.vocabulary_.items()},
    "idf": tfidf.idf_.tolist(),
    "classes": clf.classes_.tolist(),
    "coef": clf.coef_.tolist(),
    "intercept": clf.intercept_.tolist(),
}, separators=(",", ":")))
print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
