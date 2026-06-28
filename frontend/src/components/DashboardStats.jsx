import React from 'react';

export default function DashboardStats({ stats }) {
  if (!stats || !stats.loaded) {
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

  return (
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
  );
}
