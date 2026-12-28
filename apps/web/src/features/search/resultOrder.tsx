import { Fragment, type ReactNode } from "react";
import type { Explanation } from "./EvidenceScore";

type Match = { explanation?: Explanation; visual_group?: number };
const confidence = (hit: Match) => hit.explanation?.confidence ?? -1;

export function ranked<T extends Match>(items: readonly T[]): T[] {
  // Only compare scores on the same scale. Stable ties keep the API order,
  // including chronology for direct matches and clips without scores.
  const metrics = new Set(
    items.map((item) => item.explanation?.metric).filter(Boolean),
  );
  // Similarity is the original observation. The API already breaks near ties
  // across events before pagination, including when page sizes change.
  const visualOrder =
    metrics.has("similarity") &&
    items.every((item) => item.visual_group != null);
  // Direct Qwen comparisons have a different scale from the untouched
  // candidates that follow. The API already ordered these evidence levels.
  const compared = new Set(
    items
      .filter(({ explanation }) => {
        const pass = explanation?.rerank;
        return pass?.vision != null && pass.joint == null;
      })
      .map(confidence),
  );
  return [...items].sort((a, b) => {
    const level = confidence(b) - confidence(a);
    if (
      level ||
      metrics.size !== 1 ||
      visualOrder ||
      compared.has(confidence(a))
    )
      return level;
    const x = a.explanation;
    const y = b.explanation;
    if (!x || !y) return 0;
    if (x.rerank && y.rerank) return y.rerank.score - x.rerank.score;
    if (x.rerank || y.rerank) return x.rerank ? -1 : 1;
    return y.score - x.score;
  });
}

// Keep each result type's native cards, controls and headings, but allow a
// stronger match from another section to come before its weaker matches.
export function section<T extends Match>(
  name: string,
  items: readonly T[],
  render: (rows: T[], first: boolean) => ReactNode,
) {
  const ordered = ranked(items);
  return {
    name,
    levels: ordered.length ? ordered.map(confidence) : [-1],
    render: (start: number, end: number) =>
      render(ordered.slice(start, end), start === 0),
  };
}

type Section = ReturnType<typeof section>;

export function orderedSections(sections: Section[], searchId?: string) {
  const rows = sections.flatMap((group) =>
    group.levels.map((level, index) => ({ level, index, group })),
  );
  rows.sort((a, b) => b.level - a.level);
  const blocks: ReactNode[] = [];
  const suggestions: ReactNode[] = [];
  const matched = rows.some(({ level }) => level >= 2);
  // Keep coverage notices and empty states in view. A section may contain
  // both a direct match and suggestions, even when no other group intervenes.
  const weaker = (level: number) => matched && level >= 0 && level < 2;
  const count = rows.filter(({ level }) => weaker(level)).length;
  let i = 0;
  while (i < rows.length) {
    const { group, index, level } = rows[i];
    const secondary = weaker(level);
    while (
      rows[i + 1]?.group === group &&
      weaker(rows[i + 1].level) === secondary
    )
      i++;
    const target = secondary ? suggestions : blocks;
    target.push(
      <Fragment key={group.name + "/" + index}>
        {group.render(index, rows[i].index + 1)}
      </Fragment>,
    );
    i++;
  }
  if (count) {
    blocks.push(
      <details className="weaker-results" key={"suggestions/" + searchId}>
        <summary>
          Show {count} weaker {count === 1 ? "suggestion" : "suggestions"}
        </summary>
        <p>
          These clips have less evidence for your search. Check the source
          before relying on them.
        </p>
        {suggestions}
      </details>,
    );
  }
  return blocks;
}
