import { Fragment, type ReactNode } from "react";
import type { Explanation } from "./EvidenceScore";

type Match = { explanation?: Explanation };
const confidence = (hit: Match) => hit.explanation?.confidence ?? -1;

export function ranked<T extends Match>(items: readonly T[]): T[] {
  // Only compare scores on the same scale. Stable ties keep the API order,
  // including chronology for direct matches and clips without scores.
  const metrics = new Set(
    items.map((item) => item.explanation?.metric).filter(Boolean),
  );
  return [...items].sort((a, b) => {
    const level = confidence(b) - confidence(a);
    if (level || metrics.size !== 1) return level;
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

export function orderedSections(sections: Section[]) {
  const rows = sections.flatMap((group) =>
    group.levels.map((level, index) => ({ level, index, group })),
  );
  rows.sort((a, b) => b.level - a.level);
  const blocks: ReactNode[] = [];
  let i = 0;
  while (i < rows.length) {
    const { group, index } = rows[i];
    while (rows[i + 1]?.group === group) i++;
    blocks.push(
      <Fragment key={group.name + "/" + index}>
        {group.render(index, rows[i].index + 1)}
      </Fragment>,
    );
    i++;
  }
  return blocks;
}
