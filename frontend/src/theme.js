const STORAGE_KEY = "gsi_theme";

export const THEMES = [
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

export function getSavedTheme() {
  try {
    return window.localStorage.getItem(STORAGE_KEY) === "dark" ? "dark" : "light";
  } catch {
    return "light";
  }
}

export function applyTheme(theme) {
  document.documentElement.dataset.theme = theme === "dark" ? "dark" : "light";
}

export function saveTheme(theme) {
  const value = theme === "dark" ? "dark" : "light";
  try {
    window.localStorage.setItem(STORAGE_KEY, value);
  } catch {
    // Private browsing can block storage; the choice still applies for this visit.
  }
  applyTheme(value);
}
