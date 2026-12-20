// Only the object category and short product-like tokens from screen text.
// A suggestion is never submitted or persisted without an explicit action.
export function objectTerms(category?: string, ocr?: string) {
  const labels: string[] = [];
  if (category && category.length <= 48 && /^[\p{L} -]+$/u.test(category))
    labels.push(category);
  const text = ocr?.normalize("NFKC").trim();
  if (text && !/[@:/\\]|\d{6}/u.test(text)) {
    const models = text.match(
      /\b(?:[A-Za-z]{2,14}[- ]?\d{1,5}[A-Za-z]{0,3}|[A-Z]{3,12})\b/g,
    );
    for (const word of models ?? []) {
      if (!labels.includes(word)) labels.push(word);
      if (labels.length >= 3) break;
    }
  }
  return labels;
}

export function lookupUrl(value: string) {
  const q = value.trim().replace(/\s+/gu, " ");
  if (!q || q.length > 100) return;
  const url = new URL("https://duckduckgo.com/");
  url.searchParams.set("q", q);
  return url.href;
}
