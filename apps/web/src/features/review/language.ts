const names = new Intl.DisplayNames(["en"], { type: "language" });

export function languageName(code: string) {
  if (!code || code === "und") return "Unknown language";
  try {
    return names.of(code) ?? code;
  } catch {
    return code;
  }
}
