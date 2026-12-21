import { log } from "../../telemetry";
import { useState } from "react";
import { ExternalLink, ScanSearch } from "lucide-react";
import { lookupUrl, objectTerms } from "./objectTerms";
import "./object-lookup.css";

export function ObjectLookup({
  category,
  ocr,
}: {
  category?: string;
  ocr?: string;
}) {
  const [query, set] = useState("");
  const terms = objectTerms(category, ocr);
  const url = lookupUrl(query);
  return (
    <details className="object-lookup">
      <summary>
        <ScanSearch size={16} />
        Identify an object
      </summary>
      {terms.length > 0 && (
        <div className="row">
          <small>Use a clue</small>
          {terms.map((term) => (
            <button type="button" key={term} onClick={() => set(term)}>
              {term}
            </button>
          ))}
        </div>
      )}
      <label>
        Public search terms
        <input
          maxLength={100}
          placeholder="e.g. green camera X200"
          dir="auto"
          value={query}
          onChange={(e) => set(e.target.value)}
          autoComplete="off"
          spellCheck={false}
        />
      </label>
      <small>
        Open DuckDuckGo in a new tab with the text above. Remove private details
        first. No image or audio is uploaded. Web results stay separate from
        your index.
      </small>
      <button
        type="button"
        disabled={!url}
        onClick={() => {
          if (url) {
            log("INFO", "lookup.open");
            window.open(url, "_blank", "noopener,noreferrer");
          }
        }}
      >
        Search the web <ExternalLink size={14} />
      </button>
    </details>
  );
}
