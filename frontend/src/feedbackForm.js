// The beta testers' feedback form: four questions about the chatbot as a whole.
// The keys are what the API stores, so the form and the admin view share them.

export const SCALE = [1, 2, 3, 4, 5];

export const LEVEL_FIT_OPTIONS = [
  { value: "too_brief", label: "Too brief" },
  { value: "about_right", label: "About right" },
  { value: "too_detailed", label: "Too detailed" },
];

export const FORM_QUESTIONS = {
  accuracy: "How accurate were the answers?",
  level_fit: "Did the answer level give the right amount of detail?",
  usefulness: "How useful was the information for your work?",
  comment: "What was missing or wrong?",
};

export function levelFitLabel(value) {
  return LEVEL_FIT_OPTIONS.find((option) => option.value === value)?.label ?? "";
}
