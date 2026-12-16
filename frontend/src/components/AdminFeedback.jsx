import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { getAdminFeedback, getAdminFeedbackForms } from "../api";
import { FORM_QUESTIONS, LEVEL_FIT_OPTIONS, levelFitLabel } from "../feedbackForm";
import { PageHead, useAdminData } from "./AdminLayout";
import { formatDate } from "./AdminIcons";

// A rating on its own tells an administrator nothing actionable. What they need
// is the exchange: the question that was asked, the answer it got, and what the
// person said was wrong with it. So the list is one tab per conversation, and
// opening one shows those three things in that order.

function ratingLabel(rating) {
  return rating === "up" ? "Liked" : "Disliked";
}

// Both lists load together so the switch between them is instant.
async function loadFeedback() {
  const [answers, forms] = await Promise.all([getAdminFeedback(), getAdminFeedbackForms()]);
  return { ...answers, forms };
}

function FormResponses({ forms }) {
  const responses = forms?.responses ?? [];
  if (!responses.length) {
    return <p className="library-empty">No beta tester has sent the form yet.</p>;
  }
  const counts = forms.level_fit_counts ?? {};
  const fitSummary = LEVEL_FIT_OPTIONS.filter((option) => counts[option.value])
    .map((option) => `${counts[option.value]} ${option.label.toLowerCase()}`)
    .join(" · ");

  return (
    <>
      <div className="admin-stats">
        <div className="admin-stat">
          <span className="admin-stat-value">{forms.accuracy_average ?? "–"}</span>
          <span className="admin-stat-label">Accuracy, out of 5</span>
        </div>
        <div className="admin-stat">
          <span className="admin-stat-value">{forms.usefulness_average ?? "–"}</span>
          <span className="admin-stat-label">Usefulness, out of 5</span>
        </div>
        <div className="admin-stat">
          <span className="admin-stat-value">{counts.about_right ?? 0}</span>
          <span className="admin-stat-label">Said the answer level was about right</span>
          {fitSummary ? <span className="admin-stat-note">{fitSummary}</span> : null}
        </div>
      </div>

      <div className="feedback-detail form-responses">
        {responses.map((item) => (
          <article key={item.response_id} className="feedback-entry">
            <header className="feedback-entry-head">
              <span className="feedback-entry-email">{item.user_email}</span>
              <span className="feedback-entry-meta">{formatDate(item.created_at)}</span>
            </header>
            <dl className="form-answers">
              <div>
                <dt>{FORM_QUESTIONS.accuracy}</dt>
                <dd>{item.accuracy} out of 5</dd>
              </div>
              <div>
                <dt>{FORM_QUESTIONS.level_fit}</dt>
                <dd>{levelFitLabel(item.level_fit)}</dd>
              </div>
              <div>
                <dt>{FORM_QUESTIONS.usefulness}</dt>
                <dd>{item.usefulness} out of 5</dd>
              </div>
            </dl>
            <div className="feedback-field">
              <div className="feedback-field-label">{FORM_QUESTIONS.comment}</div>
              <p className="feedback-field-text">
                {item.comment || <span className="feedback-none">Nothing added.</span>}
              </p>
            </div>
          </article>
        ))}
      </div>
    </>
  );
}

export default function AdminFeedback({ head }) {
  const { data, loading, error } = useAdminData(loadFeedback, "Could not load the feedback.");
  const [openId, setOpenId] = useState("");
  const [view, setView] = useState("");

  const conversations = data?.conversations ?? [];
  const formCount = data?.forms?.count ?? 0;
  // Open on whichever list has something in it, forms first.
  const shown = view || (formCount || !conversations.length ? "forms" : "answers");
  const active =
    conversations.find((row) => row.conversation_id === openId) ?? conversations[0] ?? null;

  useEffect(() => {
    if (!openId && conversations.length) {
      setOpenId(conversations[0].conversation_id);
    }
  }, [openId, conversations]);

  if (loading) {
    return (
      <>
        <PageHead head={head} />
        <p className="library-empty">Loading…</p>
      </>
    );
  }

  if (error) {
    return (
      <>
        <PageHead head={head} />
        <div className="library-error">{error}</div>
      </>
    );
  }

  const switcher = (
    <div className="library-chips feedback-views">
      <button
        type="button"
        className={`library-chip ${shown === "forms" ? "active" : ""}`}
        onClick={() => setView("forms")}
      >
        Feedback forms
        <span className="library-chip-count">{formCount}</span>
      </button>
      <button
        type="button"
        className={`library-chip ${shown === "answers" ? "active" : ""}`}
        onClick={() => setView("answers")}
      >
        Rated answers
        <span className="library-chip-count">{data.total ?? 0}</span>
      </button>
    </div>
  );

  if (shown === "forms") {
    return (
      <>
        <PageHead head={head} />
        {switcher}
        <FormResponses forms={data.forms} />
      </>
    );
  }

  if (!conversations.length) {
    return (
      <>
        <PageHead head={head} />
        {switcher}
        <p className="library-empty">Nobody has rated an answer yet.</p>
      </>
    );
  }

  return (
    <>
      <PageHead
        head={head}
        sub={`${data.down_count} of ${data.total} rated answers were marked unhelpful.`}
      />
      {switcher}

      <div className="feedback-split">
        <div className="feedback-tabs" role="tablist" aria-orientation="vertical">
          {conversations.map((row) => (
            <button
              key={row.conversation_id}
              type="button"
              role="tab"
              aria-selected={active?.conversation_id === row.conversation_id}
              className={`feedback-tab ${
                active?.conversation_id === row.conversation_id ? "active" : ""
              }`}
              onClick={() => setOpenId(row.conversation_id)}
            >
              <span className="feedback-tab-title">Conversation about {row.title}</span>
              <span className="feedback-tab-meta">
                {row.down_count > 0 ? `${row.down_count} disliked` : `${row.count} rated`}
                {row.last_at ? ` · ${formatDate(row.last_at)}` : ""}
              </span>
            </button>
          ))}
        </div>

        <div className="feedback-detail">
          {active?.items.map((item) => (
            <article key={item.feedback_id} className="feedback-entry">
              <header className="feedback-entry-head">
                <span className={`feedback-rating ${item.rating}`}>{ratingLabel(item.rating)}</span>
                <span className="feedback-entry-meta">
                  {item.user_email}
                  {item.created_at ? ` · ${formatDate(item.created_at)}` : ""}
                </span>
              </header>

              {item.question ? (
                <div className="feedback-field">
                  <div className="feedback-field-label">Question</div>
                  <p className="feedback-field-text">{item.question}</p>
                </div>
              ) : null}

              {item.answer ? (
                <div className="feedback-field">
                  <div className="feedback-field-label">Answer</div>
                  {/* Rendered, not raw: the administrator should be looking at
                      the answer the person actually read, headings and all. */}
                  <div className="feedback-answer markdown-body">
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm, remarkMath]}
                      rehypePlugins={[rehypeKatex]}
                    >
                      {item.answer}
                    </ReactMarkdown>
                  </div>
                </div>
              ) : null}

              <div className="feedback-field">
                <div className="feedback-field-label">What they told us</div>
                <p className="feedback-field-text">
                  {item.comment || <span className="feedback-none">No comment left.</span>}
                </p>
              </div>
            </article>
          ))}
        </div>
      </div>
    </>
  );
}
