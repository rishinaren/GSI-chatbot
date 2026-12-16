import { useId, useState } from "react";
import { submitFeedbackForm } from "../api";
import { FORM_QUESTIONS, LEVEL_FIT_OPTIONS, SCALE } from "../feedbackForm";

// Beta testers answer four questions about the chatbot as a whole. Rating a
// single answer stays where it is, under that answer.

function ScaleQuestion({ name, label, value, onChange }) {
  const labelId = useId();
  return (
    <div className="form-question" role="radiogroup" aria-labelledby={labelId}>
      <span id={labelId} className="level-field-label">{label}</span>
      <div className="form-scale">
        {SCALE.map((score) => (
          <label key={score} className={`form-scale-option ${value === score ? "selected" : ""}`}>
            <input
              type="radio"
              name={name}
              value={score}
              checked={value === score}
              onChange={() => onChange(score)}
            />
            {score}
          </label>
        ))}
      </div>
      <div className="form-scale-ends" aria-hidden="true">
        <span>Not at all</span>
        <span>Very</span>
      </div>
    </div>
  );
}

export default function FeedbackFormModal({ onClose }) {
  const titleId = useId();
  const levelLabelId = useId();
  const [accuracy, setAccuracy] = useState(null);
  const [levelFit, setLevelFit] = useState("");
  const [usefulness, setUsefulness] = useState(null);
  const [comment, setComment] = useState("");
  const [sending, setSending] = useState(false);
  const [sent, setSent] = useState(false);
  const [error, setError] = useState("");

  const complete = accuracy !== null && levelFit && usefulness !== null;

  async function handleSubmit(event) {
    event.preventDefault();
    if (!complete || sending) return;
    setSending(true);
    setError("");
    try {
      await submitFeedbackForm({ accuracy, levelFit, usefulness, comment });
      setSent(true);
    } catch (sendError) {
      setError(sendError instanceof Error ? sendError.message : "Could not send your feedback.");
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="preference-overlay" role="dialog" aria-modal="true" aria-labelledby={titleId}>
      <form className="preference-card" onSubmit={handleSubmit}>
        <button type="button" className="preference-close" onClick={onClose} aria-label="Close feedback form">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M6 6l12 12M18 6L6 18" />
          </svg>
        </button>

        <h1 id={titleId}>Feedback form</h1>

        {sent ? (
          <>
            <p className="preference-subtitle">Thanks. Your feedback was sent.</p>
            <div className="preference-actions">
              <button type="button" className="preference-save" onClick={onClose}>
                Close
              </button>
            </div>
          </>
        ) : (
          <>
            <p className="preference-subtitle">Four quick questions about the chatbot.</p>

            <ScaleQuestion
              name="form-accuracy"
              label={FORM_QUESTIONS.accuracy}
              value={accuracy}
              onChange={setAccuracy}
            />

            <div className="form-question" role="radiogroup" aria-labelledby={levelLabelId}>
              <span id={levelLabelId} className="level-field-label">{FORM_QUESTIONS.level_fit}</span>
              <div className="form-choices">
                {LEVEL_FIT_OPTIONS.map((option) => (
                  <label
                    key={option.value}
                    className={`preference-option ${levelFit === option.value ? "selected" : ""}`}
                  >
                    <span>{option.label}</span>
                    <input
                      type="radio"
                      name="form-level-fit"
                      value={option.value}
                      checked={levelFit === option.value}
                      onChange={() => setLevelFit(option.value)}
                    />
                  </label>
                ))}
              </div>
            </div>

            <ScaleQuestion
              name="form-usefulness"
              label={FORM_QUESTIONS.usefulness}
              value={usefulness}
              onChange={setUsefulness}
            />

            <div className="form-question">
              <label htmlFor="form-comment" className="level-field-label">
                {FORM_QUESTIONS.comment} <span className="form-optional">Optional</span>
              </label>
              <textarea
                id="form-comment"
                className="feedback-input form-comment"
                value={comment}
                onChange={(event) => setComment(event.target.value)}
                placeholder="A standard you could not find, a wrong citation, anything else."
                maxLength={2000}
              />
            </div>

            {error ? <p className="preference-error" role="alert">{error}</p> : null}
            <div className="preference-actions">
              <button type="button" className="preference-cancel" onClick={onClose}>
                Cancel
              </button>
              <button type="submit" className="preference-save" disabled={!complete || sending}>
                {sending ? "Sending…" : "Send"}
              </button>
            </div>
          </>
        )}
      </form>
    </div>
  );
}
