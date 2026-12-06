import React, { useState } from 'react';
import { predict } from '../services/api';

const PRESETS = [
  {
    id: 'balanced',
    label: 'Balanced',
    modelId: 'distilbert/distilbert-base-uncased-finetuned-sst-2-english',
    precision: 'int8',
    hint: 'DistilBERT · Fast INT8 (best mix of accuracy and speed)'
  },
  {
    id: 'fast',
    label: 'Fast',
    modelId: 'bert-tiny-sst2-distilled',
    precision: 'int8',
    hint: 'BERT-Tiny · Compact INT8 (instant response)'
  },
  {
    id: 'exact',
    label: 'Exact',
    modelId: 'distilbert/distilbert-base-uncased-finetuned-sst-2-english',
    precision: 'fp32',
    hint: 'DistilBERT · Full FP32 precision'
  }
];

const EXAMPLES = [
  { label: "Battery efficiency", text: "The battery efficiency and execution speed on this device exceeded all my expectations." },
  { label: "Thermal throttling", text: "Constant thermal throttling and sluggish response make this hardware unusable for daily tasks." },
  { label: "Support delays", text: "Terrible customer service with endless delays, rude representatives, and zero resolution." },
  { label: "Smooth integration", text: "Very smooth integration, clear documentation, and great overall developer experience." }
];

function formatLatency(ms) {
  if (ms == null) return '—';
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

export default function SentimentAnalysisView({ onNavigate }) {
  const [presetId, setPresetId] = useState('balanced');
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const activePreset = PRESETS.find((p) => p.id === presetId) || PRESETS[0];

  const handlePredict = async (inputQuery = text, preset = activePreset) => {
    if (!inputQuery.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await predict(inputQuery.trim(), preset.modelId, preset.precision);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed");
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handlePredict();
    }
  };

  const isPositive = result?.predicted_label?.toUpperCase() === "POSITIVE";
  const posScore = result?.class_scores?.POSITIVE ?? (isPositive ? result?.confidence : 1 - (result?.confidence ?? 0));
  const negScore = result?.class_scores?.NEGATIVE ?? (!isPositive ? result?.confidence : 1 - (result?.confidence ?? 0));
  const posPct = Math.max(0, Math.min(100, posScore * 100));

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
          <h1 className="compact-header-title">Sentiment Analysis</h1>
        </div>

        <div className="mode-pill-group" role="radiogroup" aria-label="Analysis Mode">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`mode-pill-btn ${presetId === p.id ? 'active' : ''}`}
              title={p.hint}
              onClick={() => {
                setPresetId(p.id);
                if (result && text.trim()) handlePredict(text, p);
              }}
              role="radio"
              aria-checked={presetId === p.id}
            >
              {p.label}
            </button>
          ))}
        </div>
      </header>

      {/* Single-Window Instrument Workspace */}
      <div className={`instrument-workspace ${result ? 'has-result' : ''}`}>
        {/* Editorial Query Strip (No Chat Box) */}
        <section className="editorial-query-wrap" aria-label="Sentence Input">
          <div className="editorial-query-bar">
            <input
              id="sentiment-text-input"
              type="text"
              className="editorial-query-input"
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Enter a sentence to measure its sentiment..."
              autoComplete="off"
            />
            <button
              type="button"
              className="editorial-submit-btn"
              onClick={() => handlePredict()}
              disabled={loading || !text.trim()}
            >
              {loading && <span className="spinner" aria-hidden="true" />}
              <span>{loading ? "Analyzing" : "Analyze"}</span>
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
                    handlePredict(ex.text, activePreset);
                  }}
                  title={ex.text}
                >
                  {ex.label}
                </button>
                {idx < EXAMPLES.length - 1 && <span className="example-dot" aria-hidden="true">&middot;</span>}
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
          <section className="frosted-stage fade-in" aria-label="Sentiment Result">
            <div className="sentiment-hero-verdict">
              <div>
                <div style={{ fontSize: '12px', color: 'var(--color-muted)', marginBottom: '6px' }}>
                  Detected Tone
                </div>
                <div
                  className="sentiment-verdict-word"
                  style={{ color: isPositive ? 'var(--color-sentiment-pos)' : 'var(--color-sentiment-neg)' }}
                >
                  {isPositive ? 'Positive' : 'Negative'}
                </div>
              </div>

              <div style={{ textAlign: 'right' }}>
                <div style={{ fontSize: '12px', color: 'var(--color-muted)', marginBottom: '6px' }}>
                  Confidence
                </div>
                <div
                  className="sentiment-verdict-pct"
                  style={{ color: isPositive ? 'var(--color-sentiment-pos)' : 'var(--color-sentiment-neg)' }}
                >
                  {(result.confidence * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            {/* Diverging Polarity Spectrum */}
            <div className="polarity-scale-wrap">
              <div className="polarity-track" aria-hidden="true">
                <div className="polarity-center-tick" />
                <div
                  className="polarity-needle"
                  style={{
                    left: `${posPct}%`,
                    backgroundColor: isPositive ? 'var(--color-sentiment-pos)' : 'var(--color-sentiment-neg)'
                  }}
                />
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12.5px', color: 'var(--color-secondary)' }}>
                <span className="tabular-nums">Negative {(negScore * 100).toFixed(1)}%</span>
                <span style={{ color: 'var(--color-muted)', fontSize: '11.5px' }}>Neutral</span>
                <span className="tabular-nums">Positive {(posScore * 100).toFixed(1)}%</span>
              </div>
            </div>

            {/* Quiet 3-Stat Hairline Strip */}
            <div className="editorial-stats-strip">
              <div className="editorial-stat-item">
                <span className="editorial-stat-label">Response time</span>
                <span className="editorial-stat-val">{formatLatency(result.total_latency_ms)}</span>
              </div>
              <div className="editorial-stat-item">
                <span className="editorial-stat-label">Tokens processed</span>
                <span className="editorial-stat-val">{result.token_count}</span>
              </div>
              <div className="editorial-stat-item">
                <span className="editorial-stat-label">Mode</span>
                <span className="editorial-stat-val" style={{ fontFamily: 'var(--font-sans)' }}>{activePreset.label}</span>
              </div>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
