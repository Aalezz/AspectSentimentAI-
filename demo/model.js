// Runs the exported scikit-learn model: TF-IDF features and one logistic regression per aspect.
export function prepare(model, buffer) {
  const values = new Int16Array(buffer);
  const size = model.words.length + model.characters.length;
  const row = (i) => Float32Array.from(values.subarray(i * size, (i + 1) * size), (v) => v * model.scales[i]);
  let next = 1;
  return {
    offset: model.words.length,
    words: new Map(model.words.map((term, i) => [term, i])),
    characters: new Map(model.characters.map((term, i) => [term, i])),
    idf: row(0),
    aspects: model.aspects.map((aspect) => ({ ...aspect, weights: aspect.classes.map(() => row(next++)) })),
  };
}

// The same rules as scikit-learn's TfidfVectorizer: words of two or more characters, alone and in pairs.
function wordTerms(text) {
  const words = text.match(/[\p{L}\p{N}_]{2,}/gu) || [];
  return [...words, ...words.slice(1).map((word, i) => `${words[i]} ${word}`)];
}

// Pieces of 3 to 5 characters inside each word, with a space marking the word's edges.
function characterTerms(text) {
  const terms = [];
  for (const word of text.split(/\s+/).filter(Boolean)) {
    const padded = [...` ${word} `];
    for (let n = 3; n <= 5; n += 1) {
      for (let i = 0; i === 0 || i + n <= padded.length; i += 1) terms.push(padded.slice(i, i + n).join(''));
      if (n >= padded.length) break;
    }
  }
  return terms;
}

function tfidf(terms, vocabulary, idf, offset) {
  const counts = new Map();
  for (const term of terms) {
    const id = vocabulary.get(term);
    if (id !== undefined) counts.set(id + offset, (counts.get(id + offset) || 0) + 1);
  }
  const features = [...counts].map(([id, count]) => [id, (1 + Math.log(count)) * idf[id]]);
  const length = Math.hypot(...features.map(([, value]) => value)) || 1;
  return features.map(([id, value]) => [id, value / length]);
}

export function predict(model, input) {
  const text = input.toLowerCase();
  const features = [
    ...tfidf(wordTerms(text), model.words, model.idf, 0),
    ...tfidf(characterTerms(text), model.characters, model.idf, model.offset),
  ];
  return model.aspects.map(({ name, classes, intercepts, weights }) => {
    const scores = weights.map((w, i) => features.reduce((sum, [id, value]) => sum + w[id] * value, intercepts[i]));
    const highest = Math.max(...scores);
    const odds = scores.map((score) => Math.exp(score - highest));
    const total = odds.reduce((a, b) => a + b, 0);
    const best = odds.indexOf(1);
    return { aspect: name, sentiment: classes[best], probability: odds[best] / total };
  });
}
