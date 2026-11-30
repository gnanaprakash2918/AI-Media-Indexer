export type ColorSchemePreference = "system" | "light" | "dark";

const STORAGE_KEY = "color-scheme";

export function readStoredColorScheme(): ColorSchemePreference {
  try {
    const val = localStorage.getItem(STORAGE_KEY);
    if (val === "light" || val === "dark") return val;
  } catch {
    // Ignore storage access restrictions
  }
  return "system";
}

export function getSystemDarkMatches(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return true;
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

export function resolveEffectiveScheme(pref: ColorSchemePreference): "light" | "dark" {
  if (pref === "light" || pref === "dark") return pref;
  return getSystemDarkMatches() ? "dark" : "light";
}

export function applyColorScheme(pref: ColorSchemePreference): void {
  const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  const content = pref === "system" ? "light dark" : pref;
  if (meta) {
    meta.content = content;
  }
  try {
    if (pref === "system") {
      localStorage.removeItem(STORAGE_KEY);
    } else {
      localStorage.setItem(STORAGE_KEY, pref);
    }
  } catch {
    // Theme still applies to DOM even if persistence fails
  }
}

/**
 * Two-state quick comfort toggle per `dark-mode-toggle` guidance:
 * picks the opposite of currently rendered scheme; if that matches system default, removes override.
 */
export function toggleTwoStateColorScheme(currentPref: ColorSchemePreference): ColorSchemePreference {
  const rendered = resolveEffectiveScheme(currentPref);
  const target: "light" | "dark" = rendered === "dark" ? "light" : "dark";
  const systemScheme: "light" | "dark" = getSystemDarkMatches() ? "dark" : "light";
  const next: ColorSchemePreference = target === systemScheme ? "system" : target;
  applyColorScheme(next);
  return next;
}
