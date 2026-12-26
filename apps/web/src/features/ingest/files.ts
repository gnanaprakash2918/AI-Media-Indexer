export type Pair = { media: File; subtitle?: File; ambiguous: boolean };
const base = (file: File) =>
  (file.webkitRelativePath || file.name)
    .normalize("NFC")
    .replace(/\.[^.]+$/, "")
    .toLowerCase();
export function pairFiles(input: File[]) {
  const media: File[] = [];
  const subtitles = new Map<string, File[]>();
  const counts = new Map<string, number>();
  for (const file of input) {
    const stem = base(file);
    if (/\.(mp4|m4v|mov|mkv|webm|mp3|m4a|wav)$/i.test(file.name)) {
      media.push(file);
      counts.set(stem, 1 + (counts.get(stem) ?? 0));
    }
    if (/\.srt$/i.test(file.name))
      subtitles.set(stem, [...(subtitles.get(stem) ?? []), file]);
  }
  return media.map((file): Pair => {
    const stem = base(file),
      side = subtitles.get(stem);
    const ambiguous = !!side && (side.length > 1 || counts.get(stem) !== 1);
    return {
      media: file,
      subtitle: ambiguous ? undefined : side?.[0],
      ambiguous,
    };
  });
}
