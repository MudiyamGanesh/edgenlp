import React, { useState, useEffect } from 'react';
import { fetchDefaultIntentCandidates, matchIntent, evaluateIntentMatcher } from '../services/api';

const FIXED_THRESHOLD = 0.30;

const EXAMPLES = [
  { label: "Book movie seats", text: "Can I book two seats for Avatar tonight at 7 PM?" },
  { label: "Flight to Tokyo", text: "What time is the direct flight to Tokyo leaving tomorrow?" },
  { label: "Lost credit card", text: "I lost my credit card, please freeze my account immediately." },
  { label: "Off-topic question", text: "Can dogs eat broccoli or raw carrots safely?" }
];

const FALLBACK_CANDIDATES = [
  { id: "movie_ticket", name: "Book a movie ticket", description: "Reserve or purchase cinema tickets, check movie showtimes, and select theater seating." },
  { id: "travel_info", name: "Ask for travel information", description: "Inquire about flight departures, hotel reservations, train schedules, travel itineraries, and tourist attractions." },
  { id: "security_concern", name: "Report a security concern", description: "Report suspicious account activity, freeze credit cards, change compromised passwords, or report a lost mobile device." },
  { id: "refund_request", name: "Request a refund", description: "Dispute an unexpected credit card charge, return a purchased product, or request reimbursement." },
  { id: "store_hours", name: "Inquire about store hours", description: "Check physical store opening times, operating hours, office location address, and holiday schedules." }
];

function formatLatency(ms) {
  if (ms == null) return '—';
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

export default function IntentClassificationView({ onNavigate }) {
  const [candidates, setCandidates] = useState([]);
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // Hidden-until-needed Overlays
  const [showCategoriesModal, setShowCategoriesModal] = useState(false);
  const [showEvalModal, setShowEvalModal] = useState(false);

  // Candidate editing states
  const [editingId, setEditingId] = useState(null);
  const [editName, setEditName] = useState("");
  const [editDesc, setEditDesc] = useState("");
  const [showAddForm, setShowAddForm] = useState(false);
  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");

  // Held-Out Evaluation states
  const [evalLoading, setEvalLoading] = useState(false);
  const [evalResult, setEvalResult] = useState(null);

  useEffect(() => {
    let ignore = false;
    fetchDefaultIntentCandidates()
      .then((data) => {
        if (!ignore && Array.isArray(data) && data.length > 0) {
          setCandidates(data);
        } else if (!ignore) {
          setCandidates(FALLBACK_CANDIDATES);
        }
      })
      .catch(() => {
        if (!ignore) {
          setCandidates(FALLBACK_CANDIDATES);
        }
      });
    return () => { ignore = true; };
  }, []);

  const resetToDefaults = async () => {
    try {
      const data = await fetchDefaultIntentCandidates();
      setCandidates(Array.isArray(data) && data.length > 0 ? data : FALLBACK_CANDIDATES);
    } catch {
      setCandidates(FALLBACK_CANDIDATES);
    }
  };

  const handleMatch = async (inputText = text, currentCandidates = candidates) => {
    if (!inputText.trim()) return;
    if (!currentCandidates || currentCandidates.length === 0) {
      setError("At least one category is required.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await matchIntent(inputText.trim(), currentCandidates, FIXED_THRESHOLD);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Classification failed");
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleMatch();
    }
  };

  const handleAddCandidate = (e) => {
    e.preventDefault();
    if (!newName.trim() || !newDesc.trim()) return;
    const slug = newName.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '') || `intent_${Date.now()}`;
    setCandidates([...candidates, { id: slug, name: newName.trim(), description: newDesc.trim() }]);
    setNewName("");
    setNewDesc("");
    setShowAddForm(false);
  };

  const handleStartEdit = (candidate) => {
    setEditingId(candidate.id);
    setEditName(candidate.name);
    setEditDesc(candidate.description);
  };

  const handleSaveEdit = (id) => {
    if (!editName.trim() || !editDesc.trim()) return;
    setCandidates(candidates.map(c => c.id === id ? { ...c, name: editName.trim(), description: editDesc.trim() } : c));
    setEditingId(null);
  };

  const handleDeleteCandidate = (id) => {
    setCandidates(candidates.filter(c => c.id !== id));
    if (editingId === id) setEditingId(null);
  };

  const handleOpenEvaluation = async () => {
    setShowEvalModal(true);
    if (!evalResult) {
      setEvalLoading(true);
      try {
        const res = await evaluateIntentMatcher();
        setEvalResult(res);
      } catch (err) {
        setError("Failed to run accuracy check: " + (err instanceof Error ? err.message : String(err)));
      } finally {
        setEvalLoading(false);
      }
    }
  };

  const handleRerunEvaluation = async () => {
    setEvalLoading(true);
    try {
      const res = await evaluateIntentMatcher();
      setEvalResult(res);
    } catch (err) {
      setError("Failed to run accuracy check: " + (err instanceof Error ? err.message : String(err)));
    } finally {
      setEvalLoading(false);
    }
  };

  const topScorePct = result?.matched
    ? Math.max(0, Math.round((result.best_match?.similarity_score || 0) * 100))
    : Math.max(0, Math.round((result?.top_candidate?.similarity_score || 0) * 100));

  return (
    <div className="single-window-page fade-in">
      {/* Compact Header */}
      <header className="compact-header">
        <div className="compact-header-left">
          <button
            type="button"
            className="icon-home-btn"
            onClick={() => onNavigate('/')}
            aria-label="Home"
            title="Home"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
              <polyline points="9 22 9 12 15 12 15 22" />
            </svg>
          </button>
          <img src="/logo.png" alt="EdgeNLP" style={{ height: '22px', width: 'auto', display: 'block', objectFit: 'contain' }} />
          <h1 className="compact-header-title">Intent Classification</h1>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setShowCategoriesModal(true)}
            style={{ padding: '7px 12px', fontSize: '12.5px' }}
          >
            Categories ({candidates.length})
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={handleOpenEvaluation}
            style={{ padding: '7px 12px', fontSize: '12.5px' }}
          >
            Accuracy Check
          </button>
        </div>
      </header>

      {/* Single-Window Instrument Workspace */}
      <div className={`instrument-workspace ${result ? 'has-result' : ''}`}>
        {/* Editorial Query Strip (No Chat Box) */}
        <section className="editorial-query-wrap" aria-label="Query Input">
          <div className="editorial-query-bar">
            <input
              id="intent-query-input"
              type="text"
              className="editorial-query-input"
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Enter a user message to match against your categories..."
              autoComplete="off"
            />
            <button
              type="button"
              className="editorial-submit-btn"
              onClick={() => handleMatch()}
              disabled={loading || !text.trim()}
            >
              {loading && <span className="spinner" aria-hidden="true" />}
              <span>{loading ? "Classifying" : "Classify"}</span>
              {!loading && <span aria-hidden="true">&rarr;</span>}
            </button>
          </div>

          <div className="editorial-examples-row">
            <span>Try:</span>
            {EXAMPLES.map((ex, idx) => (
              <React.Fragment key={idx}>
                <button
                  type="button"
                  className="editorial-example-link"
                  onClick={() => {
                    setText(ex.text);
                    handleMatch(ex.text, candidates);
                  }}
                  title={ex.text}
                >
                  {ex.label}
                </button>
                {idx < EXAMPLES.length - 1 && <span aria-hidden="true">&middot;</span>}
              </React.Fragment>
            ))}
          </div>

          {error && (
            <div className="error-callout" role="alert">
              <div><strong>Error:</strong> {error}</div>
            </div>
          )}
        </section>

        {/* Frosted Analytical Result Stage (Hidden Until Run) */}
        {result && (
          <section className="frosted-stage fade-in" aria-label="Intent Result">
            <div className="intent-split-stage">
              {/* Left: Primary Decision */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontSize: '12.5px', fontWeight: 500, color: result.matched ? 'var(--color-intent-matched)' : 'var(--color-intent-unmatched)' }}>
                  <span
                    style={{
                      width: '7px',
                      height: '7px',
                      borderRadius: '50%',
                      backgroundColor: result.matched ? 'var(--color-intent-matched)' : 'var(--color-intent-unmatched)'
                    }}
                    aria-hidden="true"
                  />
                  <span>{result.matched ? 'Matched Category' : 'Out of Scope'}</span>
                </div>

                <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: '16px' }}>
                  <div
                    style={{
                      fontSize: 'clamp(26px, 3vw, 34px)',
                      fontWeight: 500,
                      letterSpacing: '-0.03em',
                      lineHeight: 1.1,
                      color: result.matched ? 'var(--color-charcoal)' : 'var(--color-intent-unmatched)'
                    }}
                  >
                    {result.matched ? result.best_match?.name : 'No match'}
                  </div>
                  <div
                    className="font-mono tabular-nums"
                    style={{
                      fontSize: '26px',
                      fontWeight: 500,
                      color: result.matched ? 'var(--color-intent-matched)' : 'var(--color-intent-unmatched)'
                    }}
                  >
                    {topScorePct}%
                  </div>
                </div>

                <p style={{ fontSize: '13.5px', color: 'var(--color-secondary)', lineHeight: 1.55 }}>
                  {result.matched
                    ? result.best_match?.description
                    : `None of the ${candidates.length} categories reached the 30% minimum match line (closest was "${result.top_candidate?.name}").`}
                </p>

                <div className="font-mono tabular-nums" style={{ fontSize: '12px', color: 'var(--color-muted)', paddingTop: '8px', borderTop: '1px solid var(--color-border-subtle)' }}>
                  {formatLatency(result.timing_ms.inference_time_ms)} &bull; {candidates.length} categories checked
                </div>
              </div>

              {/* Right: Aligned Ranking with 30% Threshold Tick */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '12px', color: 'var(--color-muted)' }}>
                  <span>Category Scores</span>
                  <span>30% match line</span>
                </div>

                <div className="intent-ranking-grid">
                  {result.candidates_ranked.slice(0, 5).map((c) => {
                    const meets = c.meets_threshold;
                    const pct = Math.max(0, Math.min(100, Math.round(c.similarity_score * 100)));
                    return (
                      <div key={c.id} className="intent-rank-row">
                        <span className={`intent-rank-name ${meets ? 'matched' : ''}`} title={c.name}>
                          {c.name}
                        </span>
                        <div className="intent-bar-track" aria-hidden="true">
                          <div
                            className="intent-bar-fill"
                            style={{
                              width: `${pct}%`,
                              backgroundColor: meets ? 'var(--color-intent-matched)' : 'var(--color-border-strong)'
                            }}
                          />
                          <div className="intent-threshold-tick" title="30% match threshold" />
                        </div>
                        <span
                          className="intent-rank-pct"
                          style={{ color: meets ? 'var(--color-intent-matched)' : 'var(--color-muted)' }}
                        >
                          {pct}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </section>
        )}
      </div>

      {/* Hidden-Until-Needed Categories Overlay */}
      {showCategoriesModal && (
        <div className="overlay-backdrop" onClick={() => setShowCategoriesModal(false)}>
          <div className="overlay-panel" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Manage Categories">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
              <h2 style={{ fontSize: '18px', fontWeight: 500, color: 'var(--color-charcoal)' }}>
                Active Categories ({candidates.length})
              </h2>
              <div style={{ display: 'flex', gap: '8px' }}>
                <button type="button" className="btn-secondary" onClick={() => setShowAddForm(!showAddForm)} style={{ padding: '6px 12px', fontSize: '12px' }}>
                  {showAddForm ? "Cancel" : "+ Add"}
                </button>
                <button type="button" className="btn-secondary" onClick={resetToDefaults} style={{ padding: '6px 12px', fontSize: '12px' }}>
                  Reset
                </button>
                <button type="button" className="btn-secondary" onClick={() => setShowCategoriesModal(false)} style={{ padding: '6px 12px', fontSize: '12px' }}>
                  Close
                </button>
              </div>
            </div>

            {showAddForm && (
              <form onSubmit={handleAddCandidate} style={{ background: 'var(--color-surface-subtle)', padding: '12px', borderRadius: 'var(--radius-md)', marginBottom: '12px' }}>
                <input
                  type="text"
                  placeholder="Category name"
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  className="editorial-input"
                  style={{ marginBottom: '8px' }}
                  required
                />
                <textarea
                  rows={2}
                  placeholder="Plain-language description..."
                  value={newDesc}
                  onChange={(e) => setNewDesc(e.target.value)}
                  className="editorial-textarea"
                  style={{ marginBottom: '8px' }}
                  required
                />
                <button type="submit" className="btn-primary" style={{ padding: '6px 14px', fontSize: '12px' }}>
                  Save Category
                </button>
              </form>
            )}

            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {candidates.map((c) => (
                <div key={c.id} style={{ border: '1px solid var(--color-border-subtle)', borderRadius: 'var(--radius-sm)', padding: '10px 12px' }}>
                  {editingId === c.id ? (
                    <div>
                      <input type="text" value={editName} onChange={(e) => setEditName(e.target.value)} className="editorial-input" style={{ marginBottom: '6px' }} />
                      <textarea rows={2} value={editDesc} onChange={(e) => setEditDesc(e.target.value)} className="editorial-textarea" style={{ marginBottom: '8px' }} />
                      <div style={{ display: 'flex', gap: '6px' }}>
                        <button type="button" onClick={() => handleSaveEdit(c.id)} className="btn-primary" style={{ padding: '4px 10px', fontSize: '12px' }}>Save</button>
                        <button type="button" onClick={() => setEditingId(null)} className="btn-secondary" style={{ padding: '4px 10px', fontSize: '12px' }}>Cancel</button>
                      </div>
                    </div>
                  ) : (
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '12px' }}>
                      <div>
                        <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--color-charcoal)' }}>{c.name}</div>
                        <div style={{ fontSize: '12px', color: 'var(--color-secondary)', marginTop: '2px' }}>{c.description}</div>
                      </div>
                      <div style={{ display: 'flex', gap: '4px' }}>
                        <button type="button" onClick={() => handleStartEdit(c)} title="Edit" style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--color-secondary)', padding: '4px' }}>&#9998;</button>
                        <button type="button" onClick={() => handleDeleteCandidate(c.id)} title="Delete" style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--color-signal-red)', padding: '4px' }}>&times;</button>
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Hidden-Until-Needed Accuracy Check Overlay */}
      {showEvalModal && (
        <div className="overlay-backdrop" onClick={() => setShowEvalModal(false)}>
          <div className="overlay-panel" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Accuracy Check">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
              <h2 style={{ fontSize: '18px', fontWeight: 500, color: 'var(--color-charcoal)' }}>
                Held-Out Accuracy Check
              </h2>
              <div style={{ display: 'flex', gap: '8px' }}>
                <button type="button" className="btn-secondary" onClick={handleRerunEvaluation} disabled={evalLoading} style={{ padding: '6px 12px', fontSize: '12px' }}>
                  {evalLoading ? "Running..." : "Re-run"}
                </button>
                <button type="button" className="btn-secondary" onClick={() => setShowEvalModal(false)} style={{ padding: '6px 12px', fontSize: '12px' }}>
                  Close
                </button>
              </div>
            </div>

            {evalLoading && !evalResult ? (
              <div style={{ padding: '24px 0', textAlign: 'center', color: 'var(--color-secondary)', fontSize: '14px' }}>
                Running evaluation on held-out test samples...
              </div>
            ) : evalResult && (
              <div className="telemetry-grid" style={{ marginTop: 0 }}>
                <div className="telemetry-cell">
                  <div className="telemetry-label">Test Accuracy</div>
                  <div className="telemetry-val tabular-nums" style={{ color: 'var(--color-sentiment-pos)' }}>
                    {evalResult.test_evaluation_at_selected_threshold ? (evalResult.test_evaluation_at_selected_threshold.accuracy * 100).toFixed(1) : 0}%
                  </div>
                </div>
                <div className="telemetry-cell">
                  <div className="telemetry-label">Macro-F1</div>
                  <div className="telemetry-val tabular-nums">
                    {evalResult.test_evaluation_at_selected_threshold?.macro_f1?.toFixed(4)}
                  </div>
                </div>
                <div className="telemetry-cell">
                  <div className="telemetry-label">Out-of-Scope Rejection</div>
                  <div className="telemetry-val tabular-nums" style={{ color: 'var(--color-intent-matched)' }}>
                    {evalResult.test_evaluation_at_selected_threshold ? (evalResult.test_evaluation_at_selected_threshold.out_of_scope_rejection_rate * 100).toFixed(1) : 0}%
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
