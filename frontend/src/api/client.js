/**
 * Centralized API client for the TalentGraph AI FastAPI backend.
 */

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/+$/, '');

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, options);
  if (!response.ok) {
    throw new Error(`API request failed (${response.status}): ${path}`);
  }
  return response.json();
}

export function fetchStats() {
  return requestJson('/api/stats');
}

export function fetchFeedback() {
  return requestJson('/api/feedback');
}

export function saveFeedback({ candidateId, rating, notes }) {
  return requestJson('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      candidate_id: candidateId,
      rating,
      notes,
    }),
  });
}

export function fetchCandidates(params) {
  const query = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== '') {
      query.append(key, String(value));
    }
  });
  return requestJson(`/api/candidates?${query.toString()}`);
}

export function fetchCandidateDetail(candidateId, { signal } = {}) {
  return requestJson(`/api/candidates/${encodeURIComponent(candidateId)}`, { signal });
}

export function generateCandidateReasoning(candidateId, { forceRefresh = false, signal } = {}) {
  const qs = forceRefresh ? '?force_refresh=true' : '';
  return requestJson(`/api/generate_reasoning/${encodeURIComponent(candidateId)}${qs}`, {
    method: 'POST',
    signal,
  });
}

export function getExportUrl({ wExp, wSkills, wLoc, wBeh }) {
  const params = new URLSearchParams({
    w_exp: String(wExp),
    w_skills: String(wSkills),
    w_loc: String(wLoc),
    w_beh: String(wBeh),
  });
  return `${API_BASE_URL}/api/export?${params.toString()}`;
}
