import { useEffect, useId, useState } from "react";
import { DEFAULT_ANSWER_LEVEL } from "../answerLevels";
import { THEMES, applyTheme, getSavedTheme, saveTheme } from "../theme";
import AnswerLevelSlider from "./AnswerLevelSlider";

const OPTIONS = [
  { value: "testing", label: "Testing with standards" },
  { value: "design", label: "Designing with geosynthetics" },
  { value: "both", label: "Both testing and design" },
];

export default function ChatPreferencesModal({
  initialFocus,
  initialLevel,
  onboarding,
  onSave,
  onClose,
}) {
  const titleId = useId();
  const themeLabelId = useId();
  const [theme, setTheme] = useState(getSavedTheme);
  const [focus, setFocus] = useState(initialFocus || "both");
  const [level, setLevel] = useState(initialLevel || DEFAULT_ANSWER_LEVEL);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setFocus(initialFocus || "both");
  }, [initialFocus]);

  useEffect(() => {
    setLevel(initialLevel || DEFAULT_ANSWER_LEVEL);
  }, [initialLevel]);

  useEffect(() => {
    return () => applyTheme(getSavedTheme());
  }, []);

  function previewTheme(value) {
    setTheme(value);
    applyTheme(value);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (saving) return;
    setSaving(true);
    setError("");
    try {
      await onSave({ focus, level });
      saveTheme(theme);
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not save your preference.");
    } finally {
      setSaving(false);
    }
  }

  const selectedLabel = focus === "testing" ? "Testing" : focus === "design" ? "Design" : "Both";

  return (
    <div className="preference-overlay" role="dialog" aria-modal="true" aria-labelledby={titleId}>
      <form className="preference-card" onSubmit={handleSubmit}>
        {!onboarding ? (
          <button type="button" className="preference-close" onClick={onClose} aria-label="Close settings">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M6 6l12 12M18 6L6 18" />
            </svg>
          </button>
        ) : null}

        <h1 id={titleId}>{onboarding ? "What brings you to GSI?" : "Choose your default focus"}</h1>
        <p className="preference-subtitle">
          Choose how you plan to use the chatbot. You can change this anytime in Settings.
        </p>

        <fieldset className="preference-options">
          <legend className="sr-only">Chat focus</legend>
          {OPTIONS.map((option) => (
            <label
              key={option.value}
              className={`preference-option ${focus === option.value ? "selected" : ""}`}
            >
              <span>{option.label}</span>
              <input
                type="radio"
                name="chat-focus"
                value={option.value}
                checked={focus === option.value}
                onChange={() => setFocus(option.value)}
              />
            </label>
          ))}
        </fieldset>

        <p className="sr-only" aria-live="polite">{selectedLabel} selected.</p>

        <AnswerLevelSlider value={level} onChange={setLevel} />

        {!onboarding ? (
          <div className="theme-field" role="radiogroup" aria-labelledby={themeLabelId}>
            <span id={themeLabelId} className="level-field-label">Appearance</span>
            <div className="theme-options">
              {THEMES.map((option) => (
                <label
                  key={option.value}
                  className={`preference-option ${theme === option.value ? "selected" : ""}`}
                >
                  <span>{option.label}</span>
                  <input
                    type="radio"
                    name="theme"
                    value={option.value}
                    checked={theme === option.value}
                    onChange={() => previewTheme(option.value)}
                  />
                </label>
              ))}
            </div>
          </div>
        ) : null}

        {error ? <p className="preference-error" role="alert">{error}</p> : null}
        <div className="preference-actions">
          {!onboarding ? (
            <button type="button" className="preference-cancel" onClick={onClose}>Cancel</button>
          ) : null}
          <button type="submit" className="preference-save" disabled={saving}>
            {saving ? "Saving…" : onboarding ? "Continue to chat" : "Save changes"}
          </button>
        </div>
      </form>
    </div>
  );
}
