export function firstTick(
  ms: bigint,
  origin: bigint,
  num: bigint,
  den: bigint,
) {
  if (num <= 0n || den <= 0n) throw new RangeError("Clock");
  const n = ms * den,
    d = num * 1000n;
  return origin + n / d + (n % d > 0n ? 1n : 0n);
}
export function formatElapsed(ms: number) {
  if (!Number.isSafeInteger(ms) || ms < 0) throw new RangeError("Invalid time");
  const pad = (n: number, d = 2) => String(Math.floor(n)).padStart(d, "0");
  return (
    [pad(ms / 3600000), pad((ms / 60000) % 60), pad((ms / 1000) % 60)].join(
      ":",
    ) +
    "." +
    pad(ms % 1000, 3)
  );
}
export function parseElapsed(value: string) {
  const match = /^(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)$/.exec(value);
  if (!match) throw new RangeError("Invalid time");
  const result =
    Number(match[1]) * 3600000 +
    Number(match[2]) * 60000 +
    Math.round(Number(match[3]) * 1000);
  if (!Number.isSafeInteger(result)) throw new RangeError("Time too large");
  return result;
}
