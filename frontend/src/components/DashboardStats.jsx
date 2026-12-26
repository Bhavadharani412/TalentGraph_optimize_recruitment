import React from 'react';

export default function DashboardStats({ stats }) {
  if (!stats) {
    return (
      <div className="metrics-row">
        {[1, 2, 3, 4].map((i) => (
          <div key={i} className="glass-panel" style={{ padding: '16px', height: '88px', opacity: 0.5 }}>
            <div style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>Loading metric...</div>
          </div>
        ))}
      </div>
    );
  }

  if (!stats.loaded) {
    return (
      <div
        className="glass-panel"
        style={{
          padding: '16px 20px',
          marginBottom: '16px',
          borderLeft: '3px solid var(--accent)',
          backgroundColor: 'rgba(245, 158, 11, 0.08)',
        }}
      >
        <div style={{ fontSize: '13px', fontWeight: '600', color: 'var(--accent)' }}>
          No dataset loaded ({stats.dataset_mode || 'UNINITIALIZED'} mode)
        </div>
        <div style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '4px' }}>
          Run explicit ingestion before querying the API:{' '}
          <code>python -m backend.scripts.ingest --mode SAMPLE</code> (or <code>--mode FULL</code>).
        </div>
      </div>
    );
  }

  const isSample = Boolean(stats.is_sample);
  const modeLabel = stats.dataset_mode || (isSample ? 'SAMPLE' : 'FULL');
  const ingestedLabel = stats.ingested_at ? new Date(stats.ingested_at).toLocaleString() : 'Unknown';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
      <div
        className="glass-panel"
        style={{
          padding: '10px 16px',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '8px',
          borderLeft: `3px solid ${isSample ? 'var(--accent)' : 'var(--primary)'}`,
          backgroundColor: isSample ? 'rgba(245, 158, 11, 0.08)' : 'rgba(16, 185, 129, 0.08)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: '12px' }}>
          <span
            style={{
              fontSize: '11px',
              fontWeight: '700',
              padding: '2px 8px',
              borderRadius: '10px',
              backgroundColor: isSample ? 'rgba(245, 158, 11, 0.2)' : 'rgba(16, 185, 129, 0.2)',
              color: isSample ? 'var(--accent)' : 'var(--primary)',
            }}
          >
            {isSample ? `SAMPLE DATASET (${modeLabel})` : `FULL DATASET (${modeLabel})`}
          </span>
          <span style={{ color: 'var(--text-primary)' }}>
            {(stats.candidate_count ?? stats.total).toLocaleString()} candidates loaded
            {isSample ? ' — fixture data for local development & testing' : ''}
          </span>
        </div>
        <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
          Ingested: {ingestedLabel}
        </div>
      </div>

      <div className="metrics-row">
        <div className="glass-panel" style={{ padding: '16px', position: 'relative', overflow: 'hidden' }}>
          <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Total Candidates
          </div>
          <div style={{ fontSize: '28px', fontWeight: 'bold', color: 'var(--text-primary)', marginTop: '4px' }}>
            {stats.total.toLocaleString()}
          </div>
          <div style={{ position: 'absolute', bottom: '-15px', right: '-15px', fontSize: '64px', opacity: 0.03, pointerEvents: 'none' }}>📊</div>
        </div>

        <div className="glass-panel" style={{ padding: '16px', borderLeft: '3px solid var(--danger)', position: 'relative', overflow: 'hidden' }}>
          <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Honeypots Caught
          </div>
          <div style={{ fontSize: '28px', fontWeight: 'bold', color: '#EF4444', marginTop: '4px' }}>
            {stats.honeypots.toLocaleString()}
          </div>
          <div style={{ position: 'absolute', bottom: '-15px', right: '-15px', fontSize: '64px', opacity: 0.03, pointerEvents: 'none' }}>🕷️</div>
        </div>

        <div className="glass-panel" style={{ padding: '16px', borderLeft: '3px solid var(--primary)', position: 'relative', overflow: 'hidden' }}>
          <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Qualified & Valid
          </div>
          <div style={{ fontSize: '28px', fontWeight: 'bold', color: 'var(--primary)', marginTop: '4px' }}>
            {stats.valid.toLocaleString()}
          </div>
          <div style={{ position: 'absolute', bottom: '-15px', right: '-15px', fontSize: '64px', opacity: 0.03, pointerEvents: 'none' }}>✔️</div>
        </div>

        <div className="glass-panel" style={{ padding: '16px', borderLeft: '3px solid var(--secondary)', position: 'relative', overflow: 'hidden' }}>
          <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Averages (YOE / Notice)
          </div>
          <div style={{ fontSize: '24px', fontWeight: 'bold', color: 'var(--secondary)', marginTop: '8px', display: 'flex', alignItems: 'baseline', gap: '8px' }}>
            <span>{stats.avg_yoe} <span style={{ fontSize: '12px', fontWeight: 'normal', color: 'var(--text-secondary)' }}>yrs</span></span>
            <span style={{ color: 'var(--border-color)', fontSize: '14px' }}>|</span>
            <span>{stats.avg_notice} <span style={{ fontSize: '12px', fontWeight: 'normal', color: 'var(--text-secondary)' }}>days</span></span>
          </div>
          <div style={{ position: 'absolute', bottom: '-15px', right: '-15px', fontSize: '64px', opacity: 0.03, pointerEvents: 'none' }}>⚡</div>
        </div>
      </div>
    </div>
  );
}
