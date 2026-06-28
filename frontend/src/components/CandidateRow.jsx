import React from 'react';

export default function CandidateRow({ cand, index, rank, selected, onClick, feedback }) {
  const getScoreColor = (score) => {
    if (score >= 0.8) return '#10B981'; // Emerald
    if (score >= 0.6) return '#3B82F6'; // Blue
    if (score >= 0.4) return '#F59E0B'; // Amber
    return '#EF4444'; // Red
  };

  const scorePct = Math.round(cand.score * 100);
  const scoreColor = getScoreColor(cand.score);

  return (
    <tr 
      onClick={onClick}
      className={`glass-card-hover ${selected ? 'selected-row' : ''}`}
      style={{
        cursor: 'pointer',
        background: selected ? 'rgba(16, 185, 129, 0.08)' : 'transparent',
        borderBottom: '1px solid rgba(75, 85, 99, 0.25)',
        transition: 'background 0.2s',
      }}
    >
      {/* Rank */}
      <td style={{ padding: '16px', fontWeight: '600', color: 'var(--text-secondary)', textAlign: 'center', width: '60px' }}>
        #{rank}
      </td>

      {/* Dynamic Match Score */}
      <td style={{ padding: '16px', width: '100px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span 
            style={{ 
              display: 'inline-block', 
              width: '8px', 
              height: '8px', 
              borderRadius: '50%', 
              backgroundColor: scoreColor,
              boxShadow: `0 0 8px ${scoreColor}`
            }} 
          />
          <span style={{ fontWeight: '700', color: scoreColor, fontSize: '15px' }}>
            {scorePct}%
          </span>
        </div>
      </td>

      {/* Profile summary info */}
      <td style={{ padding: '16px' }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span style={{ fontWeight: '600', fontSize: '15px', color: 'var(--text-primary)' }}>
              {cand.name}
            </span>
            {cand.is_honeypot === 1 && (
              <span style={{ 
                fontSize: '10px', 
                backgroundColor: 'rgba(239, 68, 68, 0.15)', 
                color: 'var(--danger)', 
                padding: '1px 6px', 
                borderRadius: '4px',
                border: '1px solid rgba(239, 68, 68, 0.3)',
                fontWeight: 'bold' 
              }}>
                TRAP CANDIDATE
              </span>
            )}
            {feedback && (
              <span style={{
                fontSize: '11px',
                color: feedback.rating === 'thumbs_up' ? 'var(--primary)' : 'var(--danger)',
              }}>
                {feedback.rating === 'thumbs_up' ? '👍 Shortlisted' : '👎 Rejected'}
              </span>
            )}
          </div>
          <div style={{ fontSize: '13px', color: 'var(--text-secondary)', marginTop: '2px', lineBreak: 'anywhere' }}>
            {cand.current_title} {cand.current_company ? `at ${cand.current_company}` : ''}
          </div>
          <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '4px', fontStyle: 'italic' }}>
            "{cand.headline}"
          </div>
        </div>
      </td>

      {/* Years of Experience */}
      <td style={{ padding: '16px', color: 'var(--text-primary)', fontWeight: '500', width: '90px', textAlign: 'center' }}>
        {cand.years_of_experience.toFixed(1)} yrs
      </td>

      {/* Notice Period */}
      <td style={{ padding: '16px', width: '100px', textAlign: 'center' }}>
        <span style={{ 
          fontSize: '12px',
          color: cand.notice_period_days <= 30 ? 'var(--primary)' : 'var(--text-secondary)',
          backgroundColor: cand.notice_period_days <= 30 ? 'var(--primary-glow)' : 'rgba(255,255,255,0.03)',
          padding: '2px 8px',
          borderRadius: '12px',
          border: cand.notice_period_days <= 30 ? '1px solid rgba(16, 185, 129, 0.2)' : '1px solid transparent',
        }}>
          {cand.notice_period_days} days
        </span>
      </td>

      {/* Location */}
      <td style={{ padding: '16px', color: 'var(--text-secondary)', fontSize: '13px', width: '150px' }}>
        {cand.location}
      </td>
    </tr>
  );
}
