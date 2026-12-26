import React, { useState, useEffect } from 'react';

const SERVICES_COMPANIES = new Set([
  'infosys', 'wipro', 'tcs', 'tata consultancy services', 'capgemini', 'hcl', 
  'mindtree', 'accenture', 'cognizant', 'tech mahindra', 'mphasis', 'genpact', 'genpact ai'
]);

export default function CandidateDetail({ candidateId, onClose, onFeedbackSave, initialFeedback }) {
  const [candidate, setCandidate] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  
  // Recruiter feedback state
  const [rating, setRating] = useState('');
  const [notes, setNotes] = useState('');
  const [savingFeedback, setSavingFeedback] = useState(false);

  // LLM-as-a-Judge structured reasoning state
  const [aiReasoning, setAiReasoning] = useState(null);
  const [loadingReasoning, setLoadingReasoning] = useState(false);
  const [reasoningError, setReasoningError] = useState(null);

  const fetchStructuredReasoning = (targetId, forceRefresh = false, signal = undefined) => {
    setLoadingReasoning(true);
    setReasoningError(null);
    const url = `http://127.0.0.1:8000/api/generate_reasoning/${targetId}${forceRefresh ? '?force_refresh=true' : ''}`;
    fetch(url, { method: 'POST', signal })
      .then((res) => {
        if (!res.ok) throw new Error('Failed to generate structured reasoning');
        return res.json();
      })
      .then((data) => {
        setAiReasoning(data);
        setLoadingReasoning(false);
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setReasoningError(err.message);
        setLoadingReasoning(false);
      });
  };

  useEffect(() => {
    if (!candidateId) return;

    const controller = new AbortController();
    setLoading(true);
    setCandidate(null);
    setError(null);
    setAiReasoning(null);
    setReasoningError(null);

    // Initialize feedback
    if (initialFeedback) {
      setRating(initialFeedback.rating || '');
      setNotes(initialFeedback.notes || '');
    } else {
      setRating('');
      setNotes('');
    }

    // Fetch candidate details
    fetch(`http://127.0.0.1:8000/api/candidates/${candidateId}`, { signal: controller.signal })
      .then((res) => {
        if (!res.ok) throw new Error('Failed to fetch candidate details');
        return res.json();
      })
      .then((data) => {
        setCandidate(data);
        setLoading(false);
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setError(err.message);
        setLoading(false);
      });

    // Fetch structured LLM-as-a-Judge reasoning asynchronously (with template fallback)
    fetchStructuredReasoning(candidateId, false, controller.signal);

    return () => controller.abort();
  }, [candidateId, initialFeedback]);

  const handleSaveFeedback = async () => {
    if (!rating) return;
    setSavingFeedback(true);
    try {
      const res = await fetch('http://127.0.0.1:8000/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          candidate_id: candidateId,
          rating,
          notes
        })
      });
      if (res.ok) {
        onFeedbackSave(candidateId, { rating, notes });
      }
    } catch (e) {
      console.error(e);
    } finally {
      setSavingFeedback(false);
    }
  };

  if (loading) {
    return (
      <div style={{ padding: '24px', display: 'flex', flexDirection: 'column', height: '100%', justifyContent: 'center', alignItems: 'center', gap: '16px' }}>
        <div className="spinner" style={{ border: '4px solid rgba(255,255,255,0.1)', borderTop: '4px solid var(--primary)', borderRadius: '50%', width: '40px', height: '40px', animation: 'spin 1s linear infinite' }} />
        <div style={{ color: 'var(--text-secondary)' }}>Retrieving full candidate dossier...</div>
        <style dangerouslySetInnerHTML={{__html: `
          @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        `}} />
      </div>
    );
  }

  if (error || !candidate) {
    return (
      <div style={{ padding: '24px', color: 'var(--danger)' }}>
        <h4>Error loading candidate: {error || 'No data found'}</h4>
        <button onClick={onClose} className="btn-secondary" style={{ marginTop: '16px' }}>Close</button>
      </div>
    );
  }

  const { profile, career_history, education, skills, certifications, redrob_signals } = candidate;

  // Determine required skill matches
  const skillNamesLower = skills.map(s => s.name.toLowerCase());
  
  const requiredChecks = [
    { label: 'Dense Embeddings', key: 'has_embeddings', checked: ['sentence transformers', 'embeddings', 'semantic search', 'vector search', 'vector representations'].some(s => skillNamesLower.includes(s)) },
    { label: 'Vector Databases', key: 'has_vector_db', checked: ['pinecone', 'faiss', 'weaviate', 'milvus', 'qdrant', 'pgvector', 'elasticsearch', 'opensearch'].some(s => skillNamesLower.includes(s)) },
    { label: 'Python Proficiency', key: 'has_python', checked: skillNamesLower.includes('python') },
    { label: 'Eval Frameworks', key: 'has_eval', checked: (profile.summary + " " + profile.headline + " " + career_history.map(j => j.description).join(" ")).toLowerCase().includes('ndcg') || (profile.summary + " " + profile.headline + " " + career_history.map(j => j.description).join(" ")).toLowerCase().includes('evaluation framework') }
  ];

  const niceToHaves = ['lora', 'qlora', 'peft', 'xgboost', 'learning-to-rank', 'distributed systems', 'inference optimization'];
  const matchedNice = niceToHaves.filter(s => skillNamesLower.includes(s) || (profile.summary + " " + profile.headline + " " + career_history.map(j => j.description).join(" ")).toLowerCase().includes(s));

  // Run audit checks locally to show on integrity panel
  const totalYoe = profile.years_of_experience;
  const zeroDurExpert = skills.filter(s => s.duration_months === 0 && (s.proficiency === 'expert' || s.proficiency === 'advanced')).length;
  
  const skillDurExceedsYoe = skills.some(s => s.duration_months > (totalYoe * 12 + 24));
  
  let dateMismatches = 0;
  career_history.forEach(j => {
    if (j.start_date && j.end_date) {
      try {
        const s_dt = new Date(j.start_date);
        const e_dt = new Date(j.end_date);
        const calc_months = (e_dt.getFullYear() - s_dt.getFullYear()) * 12 + (e_dt.getMonth() - s_dt.getMonth());
        if (Math.abs(j.duration_months - calc_months) > 12) {
          dateMismatches++;
        }
      } catch(e){}
    }
  });

  const sumHistoryMonths = career_history.reduce((sum, j) => sum + j.duration_months, 0);
  const sumHistoryYears = sumHistoryMonths / 12.0;
  const yoeDiscrepancy = Math.abs(totalYoe - sumHistoryYears) > 3.0;

  const isDevopsMismatch = career_history.some(j => 
    j.title.toLowerCase().includes('devops') && 
    j.description.toLowerCase().includes('react') && 
    !['terraform', 'kubernetes', 'aws', 'docker', 'infrastructure'].some(k => j.description.toLowerCase().includes(k))
  );

  const isMobileMismatch = career_history.some(j => 
    j.title.toLowerCase().includes('mobile') && 
    j.description.toLowerCase().includes('qa') &&
    j.description.toLowerCase().includes('career has been entirely in qa')
  );

  // Check foundation dates
  const startupFoundations = {
    'sarvam ai': 2023, 'krutrim': 2023, 'rephrase.ai': 2019, 'cred': 2018, 'glance': 2019
  };
  let startupAnomaly = null;
  career_history.forEach(j => {
    const company = j.company.toLowerCase();
    if (j.start_date) {
      const year = parseInt(j.start_date.split('-')[0]);
      Object.keys(startupFoundations).forEach(key => {
        if (company.includes(key) && year < startupFoundations[key]) {
          startupAnomaly = { company: j.company, year, founded: startupFoundations[key] };
        }
      });
    }
  });

  const integrityScore = (zeroDurExpert >= 3 || skillDurExceedsYoe || dateMismatches > 0 || yoeDiscrepancy || isDevopsMismatch || isMobileMismatch || startupAnomaly) ? 'FAILED' : 'CLEAN';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', overflow: 'hidden' }}>
      {/* Header */}
      <div style={{ padding: '20px', borderBottom: '1px solid var(--border-color)', display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <div>
          <button onClick={onClose} className="btn-secondary" style={{ padding: '4px 8px', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '4px', marginBottom: '8px' }}>
            ← Back to List
          </button>
          <h2 style={{ fontSize: '20px', fontWeight: 'bold' }}>{profile.anonymized_name}</h2>
          <div style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            {profile.current_title} at {profile.current_company || 'Startup'}
          </div>
          <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '2px' }}>
            📍 {profile.location}, {profile.country}
          </div>
        </div>
        <div style={{ textAlign: 'right' }}>
          <span style={{ 
            fontSize: '11px', 
            fontWeight: 'bold',
            padding: '4px 10px', 
            borderRadius: '12px', 
            backgroundColor: integrityScore === 'CLEAN' ? 'rgba(16, 185, 129, 0.12)' : 'rgba(239, 68, 68, 0.12)', 
            color: integrityScore === 'CLEAN' ? 'var(--primary)' : 'var(--danger)',
            border: integrityScore === 'CLEAN' ? '1px solid rgba(16, 185, 129, 0.2)' : '1px solid rgba(239, 68, 68, 0.2)'
          }}>
            INTEGRITY: {integrityScore}
          </span>
        </div>
      </div>

      {/* Drawer Body Scroll */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '20px' }}>
        
        {/* Profile Summary */}
        <div className="glass-panel" style={{ padding: '16px', marginBottom: '24px', backgroundColor: 'rgba(255,255,255,0.02)' }}>
          <h3 style={{ fontSize: '14px', color: 'var(--primary)', marginBottom: '8px', fontWeight: '600' }}>Executive Summary</h3>
          <p style={{ fontSize: '13px', color: 'var(--text-primary)', lineHeight: '1.6' }}>{profile.summary}</p>
        </div>

        {/* AI Judge Structured Explainability */}
        <div className="glass-panel" style={{ padding: '16px', marginBottom: '24px', border: '1px solid rgba(6,182,212,0.25)', backgroundColor: 'rgba(6,182,212,0.04)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px', gap: '8px' }}>
            <h3 style={{ fontSize: '14px', color: 'var(--secondary)', fontWeight: '600', margin: 0 }}>
              AI Judge Assessment
            </h3>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              {aiReasoning && (
                <span style={{
                  fontSize: '10px',
                  fontWeight: '600',
                  padding: '2px 8px',
                  borderRadius: '10px',
                  backgroundColor: aiReasoning.source === 'llm' ? 'rgba(16,185,129,0.15)' : 'rgba(245,158,11,0.15)',
                  color: aiReasoning.source === 'llm' ? 'var(--primary)' : 'var(--accent)',
                  border: aiReasoning.source === 'llm' ? '1px solid rgba(16,185,129,0.3)' : '1px solid rgba(245,158,11,0.3)',
                }}>
                  {aiReasoning.source === 'llm' ? `LLM: ${aiReasoning.model || 'qwen2.5:7b'}` : 'Fallback Reasoning'}
                </span>
              )}
              <button
                onClick={() => fetchStructuredReasoning(candidateId, true)}
                disabled={loadingReasoning}
                className="btn-secondary"
                style={{ padding: '2px 8px', fontSize: '11px', opacity: loadingReasoning ? 0.6 : 1 }}
              >
                {loadingReasoning ? 'Analyzing...' : 'Refresh'}
              </button>
            </div>
          </div>

          {loadingReasoning && !aiReasoning && (
            <div style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
              Generating structured candidate analysis...
            </div>
          )}

          {reasoningError && !aiReasoning && (
            <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              Structured AI analysis unavailable ({reasoningError}).
            </div>
          )}

          {aiReasoning?.reasoning && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: '12px' }}>
              <div>
                <div style={{ fontSize: '11px', fontWeight: '600', color: 'var(--primary)', marginBottom: '4px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Match Strengths
                </div>
                <ul style={{ margin: 0, paddingLeft: '18px', color: 'var(--text-primary)', lineHeight: '1.5' }}>
                  {aiReasoning.reasoning.match_strengths.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>

              <div>
                <div style={{ fontSize: '11px', fontWeight: '600', color: 'var(--accent)', marginBottom: '4px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Missing Skills / Gaps
                </div>
                {aiReasoning.reasoning.missing_skills.length > 0 ? (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                    {aiReasoning.reasoning.missing_skills.map((skill, idx) => (
                      <span key={idx} style={{ fontSize: '11px', backgroundColor: 'rgba(245,158,11,0.12)', color: 'var(--accent)', border: '1px solid rgba(245,158,11,0.25)', padding: '2px 8px', borderRadius: '10px' }}>
                        {skill}
                      </span>
                    ))}
                  </div>
                ) : (
                  <div style={{ color: 'var(--text-muted)' }}>No major skill gaps identified.</div>
                )}
              </div>

              <div>
                <div style={{ fontSize: '11px', fontWeight: '600', color: 'var(--secondary)', marginBottom: '4px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Trajectory Analysis
                </div>
                <p style={{ margin: 0, color: 'var(--text-primary)', lineHeight: '1.55' }}>
                  {aiReasoning.reasoning.trajectory_analysis}
                </p>
              </div>

              {aiReasoning.source === 'fallback' && aiReasoning.fallback_reasoning && (
                <div style={{ borderTop: '1px solid var(--border-color)', paddingTop: '8px', color: 'var(--text-secondary)', fontSize: '11px' }}>
                  <strong>Baseline Summary:</strong> {aiReasoning.fallback_reasoning}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Required Skills Matrix */}
        <div style={{ marginBottom: '24px' }}>
          <h3 style={{ fontSize: '14px', color: 'var(--primary)', marginBottom: '12px', fontWeight: '600' }}>Required Core Capability Matrix</h3>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
            {requiredChecks.map((item, idx) => (
              <div key={idx} className="glass-panel" style={{ 
                padding: '12px', 
                display: 'flex', 
                alignItems: 'center', 
                justifyContent: 'space-between',
                borderLeft: `3px solid ${item.checked ? 'var(--primary)' : 'var(--danger)'}`
              }}>
                <span style={{ fontSize: '12px', fontWeight: '500' }}>{item.label}</span>
                <span style={{ color: item.checked ? 'var(--primary)' : 'var(--danger)', fontSize: '16px', fontWeight: 'bold' }}>
                  {item.checked ? '✓' : '✗'}
                </span>
              </div>
            ))}
          </div>

          {/* Nice to Haves */}
          <div style={{ marginTop: '16px' }}>
            <h4 style={{ fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '8px' }}>Matched Nice-to-Haves</h4>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
              {matchedNice.length > 0 ? matchedNice.map((s, i) => (
                <span key={i} style={{ fontSize: '11px', backgroundColor: 'var(--secondary-glow)', color: 'var(--secondary)', border: '1px solid rgba(6,182,212,0.2)', padding: '2px 8px', borderRadius: '12px' }}>
                  {s}
                </span>
              )) : (
                <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>No nice-to-have matches found.</span>
              )}
            </div>
          </div>
        </div>

        {/* Profile Integrity Audit checklist details */}
        <div className="glass-panel" style={{ padding: '16px', marginBottom: '24px', border: '1px solid rgba(245,158,11,0.2)' }}>
          <h3 style={{ fontSize: '14px', color: 'var(--accent)', marginBottom: '12px', fontWeight: '600' }}>🕷️ Honeypot Audit Report</h3>
          
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '12px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Zero-duration expert skills:</span>
              <span style={{ fontWeight: 'bold', color: zeroDurExpert >= 3 ? 'var(--danger)' : 'var(--primary)' }}>
                {zeroDurExpert} (limit &lt; 3)
              </span>
            </div>
            
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Skill duration matches total experience:</span>
              <span style={{ fontWeight: 'bold', color: skillDurExceedsYoe ? 'var(--danger)' : 'var(--primary)' }}>
                {skillDurExceedsYoe ? 'Anomaly' : 'Clean'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Career timeline date anomalies:</span>
              <span style={{ fontWeight: 'bold', color: dateMismatches > 0 ? 'var(--danger)' : 'var(--primary)' }}>
                {dateMismatches} mismatch(es)
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Aggregate YOE consistency:</span>
              <span style={{ fontWeight: 'bold', color: yoeDiscrepancy ? 'var(--danger)' : 'var(--primary)' }}>
                {yoeDiscrepancy ? 'Anomaly' : 'Clean'} (Sum: {sumHistoryYears.toFixed(1)} yrs vs Profile: {totalYoe} yrs)
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>DevOps description overlap:</span>
              <span style={{ fontWeight: 'bold', color: isDevopsMismatch ? 'var(--danger)' : 'var(--primary)' }}>
                {isDevopsMismatch ? 'Anomaly (Devops with only React)' : 'Clean'}
              </span>
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Startup foundation anomalies:</span>
              <span style={{ fontWeight: 'bold', color: startupAnomaly ? 'var(--danger)' : 'var(--primary)' }}>
                {startupAnomaly ? `Anomaly (worked at ${startupAnomaly.company} in ${startupAnomaly.year} founded ${startupAnomaly.founded})` : 'Clean'}
              </span>
            </div>
          </div>
        </div>

        {/* Visual Career Timeline */}
        <div style={{ marginBottom: '24px' }}>
          <h3 style={{ fontSize: '14px', color: 'var(--primary)', marginBottom: '16px', fontWeight: '600' }}>Work Timeline & Career Path</h3>
          <div style={{ position: 'relative', paddingLeft: '24px', borderLeft: '2px solid var(--border-color)', marginLeft: '8px' }}>
            {career_history.map((job, i) => {
              const compClean = job.company.toLowerCase();
              const isService = SERVICES_COMPANIES.has(compClean) || ['infosys', 'wipro', 'tcs', 'accenture', 'cognizant'].some(sc => compClean.includes(sc));
              
              return (
                <div key={i} style={{ position: 'relative', marginBottom: '20px' }}>
                  {/* Timeline circle dot */}
                  <span style={{ 
                    position: 'absolute', 
                    left: '-29px', 
                    top: '4px', 
                    width: '8px', 
                    height: '8px', 
                    borderRadius: '50%', 
                    backgroundColor: isService ? '#9CA3AF' : 'var(--primary)',
                    border: '3px solid #0D1321'
                  }} />
                  <div style={{ fontSize: '11px', color: 'var(--text-secondary)', fontWeight: '500' }}>
                    {job.start_date} — {job.end_date || 'Present'} ({job.duration_months} months)
                  </div>
                  <div style={{ fontSize: '14px', fontWeight: '600', color: 'var(--text-primary)', marginTop: '2px' }}>
                    {job.title}
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginTop: '2px' }}>
                    <span style={{ fontSize: '12px', color: 'var(--secondary)', fontWeight: '500' }}>{job.company}</span>
                    <span style={{ 
                      fontSize: '9px', 
                      backgroundColor: isService ? 'rgba(255,255,255,0.05)' : 'var(--primary-glow)', 
                      color: isService ? 'var(--text-secondary)' : 'var(--primary)',
                      padding: '1px 6px',
                      borderRadius: '4px'
                    }}>
                      {isService ? 'CONSULTING / SERVICE' : 'PRODUCT'}
                    </span>
                  </div>
                  <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '6px', lineHeight: '1.5' }}>
                    {job.description}
                  </p>
                </div>
              );
            })}
          </div>
        </div>

        {/* Availability & Active Signals */}
        <div style={{ marginBottom: '24px' }}>
          <h3 style={{ fontSize: '14px', color: 'var(--primary)', marginBottom: '12px', fontWeight: '600' }}>Active Platform Signals</h3>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
            <div className="glass-panel" style={{ padding: '12px' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Recruiter Response Rate</div>
              <div style={{ fontSize: '18px', fontWeight: 'bold', color: 'var(--text-primary)', marginTop: '4px' }}>
                {Math.round(redrob_signals.recruiter_response_rate * 100)}%
              </div>
            </div>
            
            <div className="glass-panel" style={{ padding: '12px' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>GitHub Activity Score</div>
              <div style={{ fontSize: '18px', fontWeight: 'bold', color: 'var(--text-primary)', marginTop: '4px' }}>
                {redrob_signals.github_activity_score === -1 ? 'N/A' : redrob_signals.github_activity_score}
              </div>
            </div>

            <div className="glass-panel" style={{ padding: '12px' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Preferred Work Mode</div>
              <div style={{ fontSize: '15px', fontWeight: 'bold', color: 'var(--text-primary)', marginTop: '4px', textTransform: 'capitalize' }}>
                {redrob_signals.preferred_work_mode}
              </div>
            </div>

            <div className="glass-panel" style={{ padding: '12px' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Willing to Relocate</div>
              <div style={{ fontSize: '15px', fontWeight: 'bold', color: 'var(--text-primary)', marginTop: '4px' }}>
                {redrob_signals.willing_to_relocate ? 'Yes' : 'No'}
              </div>
            </div>
          </div>
        </div>

      </div>

      {/* Recruiter Review Panel (sticky bottom) */}
      <div style={{ padding: '16px', borderTop: '1px solid var(--border-color)', background: '#090E1A' }}>
        <h4 style={{ fontSize: '12px', color: 'var(--primary)', marginBottom: '8px', fontWeight: '600' }}>Review Status</h4>
        <div style={{ display: 'flex', gap: '8px', marginBottom: '8px' }}>
          <button 
            onClick={() => setRating('thumbs_up')} 
            className="btn-secondary" 
            style={{ 
              flex: 1, 
              display: 'flex', 
              alignItems: 'center', 
              justifyContent: 'center', 
              gap: '6px',
              backgroundColor: rating === 'thumbs_up' ? 'rgba(16,185,129,0.15)' : '',
              borderColor: rating === 'thumbs_up' ? 'var(--primary)' : '',
              color: rating === 'thumbs_up' ? 'var(--primary)' : '',
            }}
          >
            👍 Shortlist
          </button>
          <button 
            onClick={() => setRating('thumbs_down')} 
            className="btn-secondary" 
            style={{ 
              flex: 1, 
              display: 'flex', 
              alignItems: 'center', 
              justifyContent: 'center', 
              gap: '6px',
              backgroundColor: rating === 'thumbs_down' ? 'rgba(239,68,68,0.15)' : '',
              borderColor: rating === 'thumbs_down' ? 'var(--danger)' : '',
              color: rating === 'thumbs_down' ? 'var(--danger)' : '',
            }}
          >
            👎 Reject
          </button>
        </div>
        <textarea 
          placeholder="Add comments/notes about this candidate's fit..." 
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          style={{ width: '100%', height: '60px', padding: '8px', fontSize: '12px', resize: 'none', marginBottom: '10px' }}
        />
        <button 
          onClick={handleSaveFeedback} 
          disabled={savingFeedback || !rating}
          className="btn-primary" 
          style={{ width: '100%', opacity: !rating ? 0.5 : 1 }}
        >
          {savingFeedback ? 'Saving decision...' : 'Save Feedback Decision'}
        </button>
      </div>
    </div>
  );
}
