import React, { useState, useEffect } from 'react';
import DashboardStats from './components/DashboardStats';
import CandidateRow from './components/CandidateRow';
import CandidateDetail from './components/CandidateDetail';

export default function App() {
  // Candidate list state
  const [candidates, setCandidates] = useState([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(false);
  const [stats, setStats] = useState(null);

  // Filters state
  const [search, setSearch] = useState('');
  const [minYoe, setMinYoe] = useState(5.0); // Target 5-9 yrs
  const [maxYoe, setMaxYoe] = useState(9.0);
  const [maxNotice, setMaxNotice] = useState(90); // sub-30 preferred, up to 90
  const [skillFilter, setSkillFilter] = useState('');
  const [locationFilter, setLocationFilter] = useState('');
  const [includeHoneypots, setIncludeHoneypots] = useState(false);

  // Custom Weights state
  const [wExp, setWExp] = useState(0.25);
  const [wSkills, setWSkills] = useState(0.45);
  const [wLoc, setWLoc] = useState(0.15);
  const [wBeh, setWBeh] = useState(0.15);

  // Selection & Feedback state
  const [selectedCandidateId, setSelectedCandidateId] = useState(null);
  const [feedbackCache, setFeedbackCache] = useState({});

  // Debounced/Trigger search function
  useEffect(() => {
    fetchCandidates();
  }, [page, minYoe, maxYoe, maxNotice, skillFilter, locationFilter, includeHoneypots, wExp, wSkills, wLoc, wBeh]);

  // Separate trigger for search input (we search on button click or typing delay)
  const handleSearchSubmit = (e) => {
    if (e) e.preventDefault();
    setPage(1);
    fetchCandidates();
  };

  useEffect(() => {
    // Initial stats fetch
    fetchStats();
    fetchFeedback();
  }, []);

  const fetchStats = () => {
    fetch('http://127.0.0.1:8000/api/stats')
      .then((res) => res.json())
      .then((data) => setStats(data))
      .catch((err) => console.error('Error fetching stats:', err));
  };

  const fetchFeedback = () => {
    fetch('http://127.0.0.1:8000/api/feedback')
      .then((res) => res.json())
      .then((data) => setFeedbackCache(data))
      .catch((err) => console.error('Error fetching feedback:', err));
  };

  const fetchCandidates = () => {
    setLoading(true);
    const query = new URLSearchParams({
      page,
      limit: 15,
      search,
      min_yoe: minYoe,
      max_yoe: maxYoe,
      max_notice: maxNotice,
      include_honeypots: includeHoneypots,
      w_exp: wExp,
      w_skills: wSkills,
      w_loc: wLoc,
      w_beh: wBeh
    });

    if (skillFilter) query.append('skill', skillFilter);
    if (locationFilter) query.append('location_pref', locationFilter);

    fetch(`http://127.0.0.1:8000/api/candidates?${query.toString()}`)
      .then((res) => res.json())
      .then((data) => {
        setCandidates(data.candidates || []);
        setTotal(data.total || 0);
        setLoading(false);
      })
      .catch((err) => {
        console.error('Error fetching candidates:', err);
        setLoading(false);
      });
  };

  const handleFeedbackSave = (candidateId, decision) => {
    setFeedbackCache(prev => ({
      ...prev,
      [candidateId]: decision
    }));
    // Re-fetch stats in case it impacts shortlisted averages
    fetchStats();
  };

  const handleResetWeights = () => {
    setWExp(0.25);
    setWSkills(0.45);
    setWLoc(0.15);
    setWBeh(0.15);
  };

  const handleExportCSV = () => {
    const params = new URLSearchParams({
      w_exp: wExp,
      w_skills: wSkills,
      w_loc: wLoc,
      w_beh: wBeh
    });
    window.open(`http://127.0.0.1:8000/api/export?${params.toString()}`);
  };

  const totalPages = Math.ceil(total / 15);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh', overflow: 'hidden' }}>
      
      {/* Top Navigation / Header */}
      <header className="glass-panel" style={{ 
        margin: '16px 16px 8px 16px', 
        padding: '16px 24px', 
        display: 'flex', 
        justifyContent: 'space-between', 
        alignItems: 'center' 
      }}>
        <div>
          <h1 style={{ fontSize: '22px', fontWeight: '800', letterSpacing: '-0.02em', display: 'flex', alignItems: 'center', gap: '8px' }}>
            TalentGraph <span style={{ color: 'var(--primary)', backgroundColor: 'var(--primary-glow)', padding: '2px 8px', borderRadius: '6px', fontSize: '12px', fontWeight: 'bold' }}>AI</span>
          </h1>
          <p style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginTop: '2px' }}>
            Founding Senior AI Engineer Recruiting Co-Pilot
          </p>
        </div>
        
        <div style={{ display: 'flex', gap: '12px' }}>
          <button 
            onClick={handleExportCSV}
            className="btn-primary" 
            style={{ display: 'flex', alignItems: 'center', gap: '6px' }}
          >
            📥 Export Top 100 CSV
          </button>
        </div>
      </header>

      {/* Main Layout Area */}
      <main style={{ flex: 1, display: 'flex', gap: '16px', padding: '8px 16px 16px 16px', overflow: 'hidden' }}>
        
        {/* Left Filters Panel */}
        <section className="glass-panel" style={{ width: '320px', display: 'flex', flexDirection: 'column', overflowY: 'auto', padding: '20px' }}>
          <h3 style={{ fontSize: '14px', color: 'var(--primary)', marginBottom: '16px', fontWeight: '600', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Recruiter Controls
          </h3>

          <form onSubmit={handleSearchSubmit} style={{ display: 'flex', gap: '6px', marginBottom: '20px' }}>
            <input 
              type="text" 
              placeholder="Search names, titles..." 
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              style={{ flex: 1 }}
            />
            <button type="submit" className="btn-secondary" style={{ padding: '8px 12px' }}>🔍</button>
          </form>

          {/* Hard Filters */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', marginBottom: '24px', borderBottom: '1px solid var(--border-color)', paddingBottom: '20px' }}>
            <h4 style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>Hard Constraints</h4>
            
            {/* Experience Slider Inputs */}
            <div>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Experience: {minYoe} - {maxYoe} years</label>
              <div style={{ display: 'flex', gap: '8px', marginTop: '6px' }}>
                <input 
                  type="number" 
                  step="0.5"
                  min="0"
                  max="30"
                  value={minYoe} 
                  onChange={(e) => { setMinYoe(parseFloat(e.target.value) || 0); setPage(1); }} 
                  style={{ width: '50%' }}
                />
                <input 
                  type="number" 
                  step="0.5"
                  min="0"
                  max="30"
                  value={maxYoe} 
                  onChange={(e) => { setMaxYoe(parseFloat(e.target.value) || 0); setPage(1); }} 
                  style={{ width: '50%' }}
                />
              </div>
            </div>

            {/* Notice Period */}
            <div>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Max Notice Period: {maxNotice} days</label>
              <select 
                value={maxNotice} 
                onChange={(e) => { setMaxNotice(parseInt(e.target.value)); setPage(1); }}
                style={{ width: '100%', marginTop: '6px' }}
              >
                <option value={30}>Sub-30 Days (Immediate)</option>
                <option value={45}>45 Days</option>
                <option value={60}>60 Days</option>
                <option value={90}>90 Days</option>
                <option value={180}>All Notice Periods</option>
              </select>
            </div>

            {/* Location filter */}
            <div>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Target City (e.g. Pune, Noida)</label>
              <input 
                type="text"
                placeholder="All Cities"
                value={locationFilter} 
                onChange={(e) => { setLocationFilter(e.target.value); setPage(1); }}
                style={{ width: '100%', marginTop: '6px' }}
              />
            </div>

            {/* Skill dropdown */}
            <div>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Required Skill Focus</label>
              <select 
                value={skillFilter} 
                onChange={(e) => { setSkillFilter(e.target.value); setPage(1); }}
                style={{ width: '100%', marginTop: '6px' }}
              >
                <option value="">No Focus (All Matching)</option>
                <option value="python">Python</option>
                <option value="embeddings">Dense Embeddings</option>
                <option value="pinecone">Pinecone Vector DB</option>
                <option value="weaviate">Weaviate Vector DB</option>
                <option value="nlp">Natural Language Processing (NLP)</option>
                <option value="rag">Retrieval Augmented Generation (RAG)</option>
              </select>
            </div>

            {/* Honeypots */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginTop: '4px' }}>
              <input 
                type="checkbox" 
                id="includeHoneypots" 
                checked={includeHoneypots}
                onChange={(e) => { setIncludeHoneypots(e.target.checked); setPage(1); }}
                style={{ cursor: 'pointer' }}
              />
              <label htmlFor="includeHoneypots" style={{ fontSize: '12px', cursor: 'pointer' }}>
                Include honeypot/trap accounts
              </label>
            </div>
          </div>

          {/* Model Weight Tuning */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <h4 style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>Dynamic Ranking Weights</h4>
              <button 
                type="button" 
                onClick={handleResetWeights}
                style={{ fontSize: '10px', background: 'transparent', color: 'var(--primary)', padding: '0' }}
              >
                Reset
              </button>
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: 'var(--text-secondary)' }}>
                <span>Experience Fit:</span>
                <span>{Math.round(wExp * 100)}%</span>
              </div>
              <input 
                type="range" 
                min="0" 
                max="100" 
                value={wExp * 100} 
                onChange={(e) => setWExp(parseFloat(e.target.value) / 100)}
                style={{ width: '100%', marginTop: '6px', cursor: 'pointer' }}
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: 'var(--text-secondary)' }}>
                <span>Technical Skills:</span>
                <span>{Math.round(wSkills * 100)}%</span>
              </div>
              <input 
                type="range" 
                min="0" 
                max="100" 
                value={wSkills * 100} 
                onChange={(e) => setWSkills(parseFloat(e.target.value) / 100)}
                style={{ width: '100%', marginTop: '6px', cursor: 'pointer' }}
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: 'var(--text-secondary)' }}>
                <span>Location Fit:</span>
                <span>{Math.round(wLoc * 100)}%</span>
              </div>
              <input 
                type="range" 
                min="0" 
                max="100" 
                value={wLoc * 100} 
                onChange={(e) => setWLoc(parseFloat(e.target.value) / 100)}
                style={{ width: '100%', marginTop: '6px', cursor: 'pointer' }}
              />
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: 'var(--text-secondary)' }}>
                <span>Availability/Signals:</span>
                <span>{Math.round(wBeh * 100)}%</span>
              </div>
              <input 
                type="range" 
                min="0" 
                max="100" 
                value={wBeh * 100} 
                onChange={(e) => setWBeh(parseFloat(e.target.value) / 100)}
                style={{ width: '100%', marginTop: '6px', cursor: 'pointer' }}
              />
            </div>
          </div>
        </section>

        {/* Center / Right Results List */}
        <section style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
          
          {/* Top Metrics Cards */}
          <DashboardStats stats={stats} />

          {/* Candidates List Container */}
          <div className="glass-panel animate-fade-in" style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
            
            {/* Table Header Area */}
            <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border-color)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <h3 style={{ fontSize: '14px', fontWeight: '600' }}>
                Found Matches ({total.toLocaleString()} candidates)
              </h3>
              
              {/* Pagination controls */}
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                  Page {page} of {totalPages || 1}
                </span>
                <div style={{ display: 'flex', gap: '4px' }}>
                  <button 
                    disabled={page <= 1} 
                    onClick={() => setPage(page - 1)}
                    className="btn-secondary"
                    style={{ padding: '4px 10px', fontSize: '11px', opacity: page <= 1 ? 0.5 : 1 }}
                  >
                    ◀ Prev
                  </button>
                  <button 
                    disabled={page >= totalPages} 
                    onClick={() => setPage(page + 1)}
                    className="btn-secondary"
                    style={{ padding: '4px 10px', fontSize: '11px', opacity: page >= totalPages ? 0.5 : 1 }}
                  >
                    Next ▶
                  </button>
                </div>
              </div>
            </div>

            {/* Candidates Table */}
            <div style={{ flex: 1, overflowY: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid var(--border-color)', background: 'rgba(255,255,255,0.01)' }}>
                    <th style={{ padding: '12px 16px', fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', textAlign: 'center', width: '60px' }}>Rank</th>
                    <th style={{ padding: '12px 16px', fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', width: '100px' }}>Match Score</th>
                    <th style={{ padding: '12px 16px', fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase' }}>Candidate details</th>
                    <th style={{ padding: '12px 16px', fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', width: '90px', textAlign: 'center' }}>Experience</th>
                    <th style={{ padding: '12px 16px', fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', width: '100px', textAlign: 'center' }}>Notice</th>
                    <th style={{ padding: '12px 16px', fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', width: '150px' }}>Current Location</th>
                  </tr>
                </thead>
                <tbody>
                  {loading ? (
                    <tr>
                      <td colSpan={6} style={{ padding: '48px 0', textAlign: 'center', color: 'var(--text-secondary)' }}>
                        Evaluating model weights and loading candidates...
                      </td>
                    </tr>
                  ) : candidates.length === 0 ? (
                    <tr>
                      <td colSpan={6} style={{ padding: '48px 0', textAlign: 'center', color: 'var(--text-secondary)' }}>
                        No candidates match the specified filters. Try relaxing your constraints.
                      </td>
                    </tr>
                  ) : (
                    candidates.map((cand, idx) => {
                      const absoluteRank = (page - 1) * 15 + idx + 1;
                      return (
                        <CandidateRow 
                          key={cand.candidate_id}
                          cand={cand}
                          rank={absoluteRank}
                          selected={selectedCandidateId === cand.candidate_id}
                          onClick={() => setSelectedCandidateId(cand.candidate_id)}
                          feedback={feedbackCache[cand.candidate_id]}
                        />
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>

          </div>
        </section>

        {/* Right Detail Panel Drawer Overlay */}
        <section className={`drawer ${selectedCandidateId ? 'active' : ''}`}>
          {selectedCandidateId && (
            <CandidateDetail 
              candidateId={selectedCandidateId}
              onClose={() => setSelectedCandidateId(null)}
              onFeedbackSave={handleFeedbackSave}
              initialFeedback={feedbackCache[selectedCandidateId]}
            />
          )}
        </section>
        
        {/* Background Click Overlay */}
        <div 
          className={`drawer-overlay ${selectedCandidateId ? 'active' : ''}`} 
          onClick={() => setSelectedCandidateId(null)}
        />

      </main>
    </div>
  );
}
