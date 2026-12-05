import React, { useState } from 'react';

const WORKFLOWS = [
  {
    id: 'sentiment',
    route: '/sentiment',
    title: 'Sentiment Analysis',
    description:
      'Check if a sentence sounds positive or negative, and compare how fast different compressed models run on your device.',
    sampleInput: '"The battery efficiency and execution speed exceeded my expectations."',
    sampleOutput: 'POSITIVE · 99.8%',
    sampleMeta: '7.3 ms',
  },
  {
    id: 'intent',
    route: '/intent',
    title: 'Intent Classification',
    description:
      "Sort user messages into your own custom categories, and automatically flag anything that doesn't fit.",
    sampleInput: '"What time is the direct flight to Tokyo leaving tomorrow?"',
    sampleOutput: 'Travel information',
    sampleMeta: '0.74 match',
  },
];

export default function HomeView({ onNavigate }) {
  const [activeId, setActiveId] = useState('sentiment');
  const activeWorkflow = WORKFLOWS.find((w) => w.id === activeId) || WORKFLOWS[0];

  return (
    <div className="hero-shell fade-in">
      {/* Centered Brand Logo */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '12px' }}>
        <img
          src="/logo.png"
          alt="EdgeNLP logo"
          style={{ height: '32px', width: 'auto', display: 'block', objectFit: 'contain' }}
        />
        <span className="brand-wordmark" style={{ cursor: 'default', fontSize: '20px' }}>
          EdgeNLP
        </span>
      </div>

      {/* Centered Display Hero */}
      <section style={{ textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        <h1 className="hero-display-h1">
          <span>Turning language into</span>
          <span>
            <span style={{ position: 'relative', display: 'inline-block' }}>
              actionable
              <svg
                viewBox="0 0 320 18"
                preserveAspectRatio="none"
                aria-hidden="true"
                style={{
                  position: 'absolute',
                  left: 0,
                  right: 0,
                  bottom: '-0.06em',
                  width: '100%',
                  height: '0.16em',
                  color: 'var(--color-signal-red)',
                  pointerEvents: 'none',
                }}
              >
                <path
                  d="M3 13 C 95 4, 210 4, 317 11"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="5"
                  strokeLinecap="round"
                />
              </svg>
            </span>{' '}
            intelligence
          </span>
        </h1>
        <p className="hero-sub" style={{ marginInline: 'auto' }}>
          Run sentiment analysis and intent detection directly on your device—fast, private, and without cloud APIs.
        </p>
      </section>

      {/* Living Workflow Selector (No Cards) */}
      <section className="living-selector-wrap" aria-label="Select a workflow">
        <div className="living-options">
          {WORKFLOWS.map((w) => {
            const isActive = w.id === activeId;
            return (
              <button
                key={w.id}
                type="button"
                className={`living-option-btn ${isActive ? 'active' : ''}`}
                onMouseEnter={() => setActiveId(w.id)}
                onFocus={() => setActiveId(w.id)}
                onClick={() => onNavigate(w.route)}
              >
                <span className="living-option-title">
                  <span className="living-option-dot" aria-hidden="true" />
                  <span>{w.title}</span>
                </span>
                <span className="living-option-arrow">Open &rarr;</span>
              </button>
            );
          })}
        </div>

        <div className="living-preview" aria-live="polite">
          <p className="living-preview-desc">{activeWorkflow.description}</p>
          <div className="living-preview-sample">
            <span style={{ fontSize: '13px', color: 'var(--color-charcoal)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {activeWorkflow.sampleInput}
            </span>
            <span className="font-mono tabular-nums" style={{ fontSize: '12px', fontWeight: 500, color: 'var(--color-signal-red)', whiteSpace: 'nowrap' }}>
              {activeWorkflow.sampleOutput} &bull; {activeWorkflow.sampleMeta}
            </span>
          </div>
        </div>
      </section>
    </div>
  );
}
