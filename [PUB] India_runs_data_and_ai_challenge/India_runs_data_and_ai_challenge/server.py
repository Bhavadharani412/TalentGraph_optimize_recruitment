import os
import json
import sqlite3
from datetime import datetime
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
import io
import csv

REF_DATE = datetime(2026, 6, 28)

FOUNDATION_YEARS = {
    'sarvam ai': 2023,
    'krutrim': 2023,
    'rephrase.ai': 2019,
    'cred': 2018,
    'glance': 2019,
    'observe.ai': 2017,
    'aganitha': 2017,
    'saarthi.ai': 2017,
    'niramai': 2016,
    'wysa': 2015,
    'swiggy': 2014,
    'razorpay': 2014,
    'unacademy': 2015,
    'pharmeasy': 2015,
    'upgrad': 2015,
    'phonepe': 2015,
    'meesho': 2015,
    'nykaa': 2012,
    "byju's": 2011,
    'ola': 2010,
    'paytm': 2010,
    'freshworks': 2010,
    'zomato': 2008,
    'dream11': 2008,
    'policybazaar': 2008,
    'inmobi': 2007
}

SERVICES_COMPANIES = {
    'infosys', 'wipro', 'tcs', 'tata consultancy services', 'capgemini', 'hcl', 
    'mindtree', 'accenture', 'cognizant', 'tech mahindra', 'mphasis', 'genpact', 'genpact ai'
}

app = FastAPI(title="TalentGraph AI API", version="1.0.0")

# Enable CORS for React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory database cache
CANDIDATES_CACHE = []
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "candidates.db")

def parse_date(date_str):
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except:
        return None

def preprocess_candidates():
    global CANDIDATES_CACHE
    if not os.path.exists(DB_PATH):
        print("Database not found! Please run ingest.py first.")
        return
        
    print("Loading database cache into memory...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Check if tables exist
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='candidates'")
    if not cursor.fetchone():
        print("Candidates table does not exist yet. Waiting for ingestion...")
        conn.close()
        return

    cursor.execute("""
    SELECT candidate_id, is_honeypot, honeypot_reason, base_score, base_reasoning, raw_json 
    FROM candidates
    """)
    rows = cursor.fetchall()
    
    temp_cache = []
    for row in rows:
        cand_id, is_hp, hp_reason, b_score, b_reason, raw = row
        cand = json.loads(raw)
        profile = cand.get('profile', {})
        skills = cand.get('skills', [])
        history = cand.get('career_history', [])
        signals = cand.get('redrob_signals', {})
        
        # Precompute boolean flags and metrics
        yoe = profile.get('years_of_experience', 0.0)
        loc = (profile.get('location', '') + ", " + profile.get('country', '')).lower()
        
        skill_names = {s['name'].lower(): s for s in skills}
        
        embeddings_skills = ['sentence transformers', 'embeddings', 'semantic search', 'vector search', 'vector representations']
        has_embeddings = any(sk in skill_names for sk in embeddings_skills)
        
        vector_db_skills = ['pinecone', 'faiss', 'weaviate', 'milvus', 'qdrant', 'pgvector', 'elasticsearch', 'opensearch']
        has_vector_db = any(sk in skill_names for sk in vector_db_skills)
        
        has_python = 'python' in skill_names
        
        full_text = (profile.get('summary', '') + ' ' + profile.get('headline', '')).lower()
        for j in history:
            full_text += ' ' + j.get('description', '').lower()
            
        eval_keywords = ['ndcg', 'mrr', 'map', 'a/b test', 'ab test', 'offline evaluation', 'evaluation framework']
        has_eval = any(kw in full_text for kw in eval_keywords)
        
        nice_to_haves = ['lora', 'qlora', 'peft', 'xgboost', 'learning-to-rank', 'distributed systems', 'inference optimization']
        nice_matches = sum(1 for sk in nice_to_haves if sk in skill_names or sk in full_text)
        
        # Penalties precomputation
        all_service = True
        company_durations = []
        for j in history:
            comp = j.get('company', '').lower()
            dur = j.get('duration_months', 0)
            is_service = any(sc in comp for sc in SERVICES_COMPANIES)
            if not is_service:
                all_service = False
            company_durations.append(dur)
            
        avg_duration = sum(company_durations) / len(company_durations) if company_durations else 0
        title_chaser_penalty = 1.0
        if len(company_durations) >= 3 and avg_duration < 18:
            title_chaser_penalty = 0.7
            
        cv_speech_skills = ['computer vision', 'image classification', 'yolo', 'speech recognition', 'tts', 'diffusion models']
        has_cv_speech = any(sk in skill_names for sk in cv_speech_skills)
        has_nlp_ir = any(sk in skill_names for sk in ['nlp', 'information retrieval', 'semantic search', 'rag']) or has_embeddings or has_vector_db
        
        cv_speech_penalty = 1.0
        if has_cv_speech and not has_nlp_ir:
            cv_speech_penalty = 0.5
            
        has_langchain_rag = any(sk in skill_names for sk in ['langchain', 'rag'])
        has_pre_llm_ml = any(sk in skill_names for sk in ['machine learning', 'deep learning', 'nlp', 'sentence transformers', 'tensorflow', 'pytorch', 'scikit-learn']) or (yoe > 4.0 and any(kw in full_text for kw in ['scikit-learn', 'xgboost', 'pytorch', 'tensorflow']))
        
        langchain_penalty = 1.0
        if has_langchain_rag and not has_pre_llm_ml:
            langchain_penalty = 0.5
            
        current_title = profile.get('current_title', '').lower()
        is_pure_research = ('researcher' in current_title or 'scientist' in current_title or 'academic' in current_title or 'postdoc' in current_title) and not any(kw in current_title for kw in ['engineer', 'developer', 'lead', 'manager'])
        research_penalty = 0.5 if is_pure_research else 1.0
        
        # Last active date
        last_active = parse_date(signals.get('last_active_date'))
        days_since_active = (REF_DATE - last_active).days if last_active else None
        
        temp_cache.append({
            'candidate_id': cand_id,
            'name': profile.get('anonymized_name'),
            'headline': profile.get('headline'),
            'current_title': profile.get('current_title'),
            'current_company': profile.get('current_company'),
            'years_of_experience': yoe,
            'location': profile.get('location'),
            'country': profile.get('country'),
            'is_honeypot': is_hp,
            'honeypot_reason': hp_reason,
            'base_score': b_score,
            'base_reasoning': b_reason,
            'notice_period_days': signals.get('notice_period_days', 90),
            'willing_to_relocate': 1 if signals.get('willing_to_relocate') else 0,
            'recruiter_response_rate': signals.get('recruiter_response_rate', 0.0),
            'github_activity_score': signals.get('github_activity_score', -1.0),
            'days_since_active': days_since_active,
            'open_to_work_flag': 1 if signals.get('open_to_work_flag') else 0,
            'saved_by_recruiters_30d': signals.get('saved_by_recruiters_30d', 0),
            
            # Match components
            'has_embeddings': has_embeddings,
            'has_vector_db': has_vector_db,
            'has_python': has_python,
            'has_eval': has_eval,
            'nice_matches': nice_matches,
            
            # Penalties
            'all_service': all_service,
            'title_chaser_penalty': title_chaser_penalty,
            'cv_speech_penalty': cv_speech_penalty,
            'langchain_penalty': langchain_penalty,
            'research_penalty': research_penalty,
            
            # List of skills for easy filtering
            'skills_list': [s['name'].lower() for s in skills]
        })
        
    CANDIDATES_CACHE = temp_cache
    conn.close()
    print(f"Cache successfully loaded: {len(CANDIDATES_CACHE)} records.")

def compute_dynamic_score(cand, w_exp, w_skills, w_loc, w_beh):
    # 1. Experience Level
    yoe = cand['years_of_experience']
    if 6.0 <= yoe <= 8.5:
        yoe_score = 1.0
    elif 5.0 <= yoe < 6.0:
        yoe_score = 0.8
    elif 8.5 < yoe <= 9.5:
        yoe_score = 0.8
    elif 4.0 <= yoe < 5.0:
        yoe_score = 0.5
    elif 9.5 < yoe <= 11.0:
        yoe_score = 0.5
    else:
        yoe_score = 0.1
        
    # 2. Location Score
    loc = (cand['location'] + ", " + cand['country']).lower()
    in_preferred_city = any(city in loc for city in ['pune', 'noida', 'delhi', 'ncr', 'hyderabad', 'mumbai', 'gurgaon', 'ghaziabad', 'faridabad'])
    in_india = 'india' in loc
    in_tier1_city = in_preferred_city or any(city in loc for city in ['bangalore', 'chennai', 'kolkata'])
    
    if in_preferred_city:
        loc_score = 1.0
    elif in_tier1_city:
        loc_score = 0.9 if cand['willing_to_relocate'] else 0.7
    elif in_india:
        loc_score = 0.7 if cand['willing_to_relocate'] else 0.4
    else:
        loc_score = 0.2 if cand['willing_to_relocate'] else 0.05
        
    if loc_score <= 0.1 or cand['all_service']:
        return None
        
    # 3. Skills Score
    skill_score = 0.0
    if cand['has_embeddings']: skill_score += 0.25
    if cand['has_vector_db']: skill_score += 0.25
    if cand['has_python']: skill_score += 0.15
    if cand['has_eval']: skill_score += 0.20
    skill_score += min(0.15, cand['nice_matches'] * 0.05)
    
    if not (cand['has_embeddings'] or cand['has_vector_db'] or cand['has_eval']):
        return None
        
    # 4. Behavioral Score
    notice = cand['notice_period_days']
    if notice <= 30:
        notice_mult = 1.0
    elif notice <= 45:
        notice_mult = 0.9
    elif notice <= 60:
        notice_mult = 0.8
    elif notice <= 90:
        notice_mult = 0.6
    else:
        notice_mult = 0.4
        
    days_since_active = cand['days_since_active']
    if days_since_active is not None:
        if days_since_active <= 30:
            active_mult = 1.0
        elif days_since_active <= 90:
            active_mult = 0.8
        elif days_since_active <= 180:
            active_mult = 0.6
        else:
            active_mult = 0.2
    else:
        active_mult = 0.5
        
    resp_rate = cand['recruiter_response_rate']
    if resp_rate >= 0.6:
        resp_mult = 1.0
    elif resp_rate >= 0.3:
        resp_mult = 0.8
    else:
        resp_mult = 0.5
        
    behavioral_score = notice_mult * active_mult * resp_mult
    
    # Bonuses
    bonus = 0.0
    if cand['open_to_work_flag']: bonus += 0.05
    if cand['github_activity_score'] > 40: bonus += 0.05
    if cand['saved_by_recruiters_30d'] > 2: bonus += 0.05
    
    # Calculate score
    base_score = (yoe_score * w_exp) + (skill_score * w_skills) + (loc_score * w_loc) + (behavioral_score * w_beh) + bonus
    final_score = base_score * cand['title_chaser_penalty'] * cand['cv_speech_penalty'] * cand['langchain_penalty'] * cand['research_penalty']
    final_score = max(0.0, min(1.0, final_score))
    
    return final_score

def ensure_feedback_table():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS feedback (
        candidate_id TEXT PRIMARY KEY,
        rating TEXT,
        notes TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    conn.commit()
    conn.close()

# Startup setup
@app.on_event("startup")
def startup_event():
    ensure_feedback_table()
    preprocess_candidates()

class FeedbackModel(BaseModel):
    candidate_id: str
    rating: str
    notes: str = ""

@app.post("/api/feedback")
def save_feedback(fb: FeedbackModel):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("""
        INSERT OR REPLACE INTO feedback (candidate_id, rating, notes)
        VALUES (?, ?, ?)
        """, (fb.candidate_id, fb.rating, fb.notes))
        conn.commit()
    except Exception as e:
        conn.close()
        raise HTTPException(status_code=500, detail=str(e))
    conn.close()
    return {"status": "success"}

@app.get("/api/feedback")
def get_all_feedback():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT candidate_id, rating, notes FROM feedback")
    rows = cursor.fetchall()
    conn.close()
    return {r[0]: {"rating": r[1], "notes": r[2]} for r in rows}

@app.get("/api/stats")
def get_stats():
    if not CANDIDATES_CACHE:
        # DB might not have loaded yet
        return {"loaded": False, "total": 0}
        
    total_cand = len(CANDIDATES_CACHE)
    honeypots = sum(1 for c in CANDIDATES_CACHE if c['is_honeypot'] == 1)
    valid_cands = total_cand - honeypots
    
    # Calculate distributions
    yoe_avg = sum(c['years_of_experience'] for c in CANDIDATES_CACHE if not c['is_honeypot']) / max(1, valid_cands)
    notice_avg = sum(c['notice_period_days'] for c in CANDIDATES_CACHE if not c['is_honeypot']) / max(1, valid_cands)
    
    locations = {}
    for c in CANDIDATES_CACHE:
        if not c['is_honeypot']:
            loc = c['location']
            locations[loc] = locations.get(loc, 0) + 1
    top_locations = sorted(locations.items(), key=lambda x: x[1], reverse=True)[:5]
    
    return {
        "loaded": True,
        "total": total_cand,
        "honeypots": honeypots,
        "valid": valid_cands,
        "avg_yoe": round(yoe_avg, 2),
        "avg_notice": round(notice_avg, 1),
        "top_locations": [{"city": k, "count": v} for k, v in top_locations]
    }

@app.get("/api/candidates")
def list_candidates(
    page: int = 1,
    limit: int = 50,
    search: str = "",
    min_yoe: float = 0.0,
    max_yoe: float = 50.0,
    max_notice: int = 180,
    include_honeypots: bool = False,
    skill: str = None,
    location_pref: str = None,
    # Weights parameters
    w_exp: float = 0.25,
    w_skills: float = 0.45,
    w_loc: float = 0.15,
    w_beh: float = 0.15
):
    if not CANDIDATES_CACHE:
        # Load cache if empty
        preprocess_candidates()
        if not CANDIDATES_CACHE:
            return {"total": 0, "candidates": []}

    # Normalize weights
    total_w = w_exp + w_skills + w_loc + w_beh
    if total_w > 0:
        w_exp /= total_w
        w_skills /= total_w
        w_loc /= total_w
        w_beh /= total_w
        
    filtered = []
    search_lower = search.strip().lower()
    skill_lower = skill.strip().lower() if skill else None
    loc_lower = location_pref.strip().lower() if location_pref else None
    
    for cand in CANDIDATES_CACHE:
        # 1. Honeypot check
        if cand['is_honeypot'] and not include_honeypots:
            continue
            
        # 2. Years of experience check
        if not (min_yoe <= cand['years_of_experience'] <= max_yoe):
            continue
            
        # 3. Notice period check
        if cand['notice_period_days'] > max_notice:
            continue
            
        # 4. Location check
        if loc_lower:
            loc = (cand['location'] + ", " + cand['country']).lower()
            if loc_lower not in loc:
                continue
                
        # 5. Skill filter
        if skill_lower:
            if skill_lower not in cand['skills_list']:
                continue
                
        # 6. Text Search check
        if search_lower:
            cand_search_text = (cand['name'] + " " + cand['headline'] + " " + (cand['current_title'] or '') + " " + (cand['current_company'] or '')).lower()
            if search_lower not in cand_search_text:
                continue
                
        # Calculate dynamic score
        if cand['is_honeypot']:
            score = 0.0
            reasoning = f"Excluded: Honeypot ({cand['honeypot_reason']})"
        else:
            score = compute_dynamic_score(cand, w_exp, w_skills, w_loc, w_beh)
            if score is None:
                continue  # Excluded by hard constraints
            reasoning = cand['base_reasoning']
            
        filtered.append({
            'candidate_id': cand['candidate_id'],
            'name': cand['name'],
            'headline': cand['headline'],
            'years_of_experience': cand['years_of_experience'],
            'location': cand['location'],
            'current_company': cand['current_company'],
            'current_title': cand['current_title'],
            'notice_period_days': cand['notice_period_days'],
            'score': score,
            'reasoning': reasoning,
            'is_honeypot': cand['is_honeypot'],
            'honeypot_reason': cand['honeypot_reason']
        })
        
    # Sort results
    filtered.sort(key=lambda x: (-round(x['score'], 4), x['candidate_id']))
    
    # Slice pagination
    total = len(filtered)
    start_idx = (page - 1) * limit
    end_idx = start_idx + limit
    paginated = filtered[start_idx:end_idx]
    
    return {
        "total": total,
        "page": page,
        "limit": limit,
        "candidates": paginated
    }

@app.get("/api/candidates/{candidate_id}")
def get_candidate_details(candidate_id: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT raw_json FROM candidates WHERE candidate_id = ?", (candidate_id,))
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        raise HTTPException(status_code=404, detail="Candidate not found")
        
    return json.loads(row[0])

@app.get("/api/export")
def export_csv(
    w_exp: float = 0.25,
    w_skills: float = 0.45,
    w_loc: float = 0.15,
    w_beh: float = 0.15
):
    if not CANDIDATES_CACHE:
        preprocess_candidates()
        if not CANDIDATES_CACHE:
            return {"error": "No data loaded"}

    # Normalize weights
    total_w = w_exp + w_skills + w_loc + w_beh
    if total_w > 0:
        w_exp /= total_w
        w_skills /= total_w
        w_loc /= total_w
        w_beh /= total_w

    results = []
    for cand in CANDIDATES_CACHE:
        if cand['is_honeypot']:
            continue
        score = compute_dynamic_score(cand, w_exp, w_skills, w_loc, w_beh)
        if score is None:
            continue
        results.append({
            'candidate_id': cand['candidate_id'],
            'score': score,
            'reasoning': cand['base_reasoning']
        })

    # Sort
    results.sort(key=lambda x: (-round(x['score'], 4), x['candidate_id']))
    top_100 = results[:100]

    # Generate CSV in memory
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['candidate_id', 'rank', 'score', 'reasoning'])
    
    for idx, item in enumerate(top_100, 1):
        writer.writerow([
            item['candidate_id'],
            idx,
            round(item['score'], 4),
            item['reasoning']
        ])
        
    output.seek(0)
    
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode('utf-8')),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=custom_submission.csv"}
    )

if __name__ == "__main__":
    import uvicorn
    # Pre-warm cache
    ensure_feedback_table()
    preprocess_candidates()
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
