// Mirrors src/preprocess.py clean_text + sklearn TfidfVectorizer + LogisticRegression.
export function cleanText(text) {
  return String(text)
    .toLowerCase()
    .replace(/http\S+|www\S+/g, " ")
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function predict(model, subject = "", description = "") {
  const tokens = cleanText(`${subject} ${description}`).match(/\b\w\w+\b/g) || [];
  const counts = new Map();
  const [lo, hi] = model.ngram;
  for (let n = lo; n <= hi; n++) {
    for (let i = 0; i + n <= tokens.length; i++) {
      const term = tokens.slice(i, i + n).join(" ");
      if (!Object.hasOwn(model.vocab, term)) continue;
      const idx = model.vocab[term];
      counts.set(idx, (counts.get(idx) || 0) + 1);
    }
  }

  const features = [...counts].map(([idx, c]) => [
    idx,
    (model.sublinear ? 1 + Math.log(c) : c) * model.idf[idx],
  ]);
  const norm = Math.hypot(...features.map(([, v]) => v)) || 1;

  const scores = model.classes.map((_, k) =>
    features.reduce((s, [i, v]) => s + (model.coef[k][i] * v) / norm, model.intercept[k]),
  );
  const max = Math.max(...scores);
  const exp = scores.map((s) => Math.exp(s - max));
  const total = exp.reduce((a, b) => a + b, 0);
  const probabilities = Object.fromEntries(model.classes.map((c, k) => [c, exp[k] / total]));
  const queue = model.classes[scores.indexOf(max)];

  return { queue, confidence: probabilities[queue], matched_terms: features.length, probabilities };
}
