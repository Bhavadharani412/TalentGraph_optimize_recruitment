import json
import sqlite3
import os
import sys
from datetime import datetime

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

def parse_date(date_str):
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except:
        return None

def is_honeypot(cand):
    profile = cand.get('profile', {})
    skills = cand.get('skills', [])
    history = cand.get('career_history', [])
    yoe = profile.get('years_of_experience', 0)
    
    # 1. Zero duration expert/advanced skills
    zero_dur_expert = sum(1 for s in skills if s.get('duration_months', 0) == 0 and s.get('proficiency') in ['expert', 'advanced'])
    if zero_dur_expert >= 3:
        return True, f"Zero duration expert/advanced skills: {zero_dur_expert}"
        
    # 2. Skill duration exceeds total experience
    for s in skills:
        dur = s.get('duration_months', 0)
        if dur > (yoe * 12 + 24) and yoe > 0:
            return True, f"Skill duration {dur} months exceeds YOE {yoe} years"
            
    # 3. Discrepancy in job dates vs duration
    for j in history:
        start = j.get('start_date')
        end = j.get('end_date')
        if start and end:
            try:
                s_dt = datetime.strptime(start, "%Y-%m-%d")
                e_dt = datetime.strptime(end, "%Y-%m-%d")
                calc_months = (e_dt.year - s_dt.year) * 12 + (e_dt.month - s_dt.month)
                dur = j.get('duration_months', 0)
                if abs(dur - calc_months) > 12:
                    return True, f"Job duration mismatch: {start} to {end} is {calc_months}m, but duration is {dur}"
            except:
                pass
                
    # 4. Total YOE discrepancy
    total_history_months = sum(j.get('duration_months', 0) for j in history)
    total_history_years = total_history_months / 12.0
    if abs(yoe - total_history_years) > 3.0:
        return True, f"YOE discrepancy: profile YOE {yoe} vs career history {total_history_years:.2f}"
        
    # 5. Career history mismatches
    for j in history:
        title = j.get('title', '').lower()
        desc = j.get('description', '').lower()
        if 'devops' in title and 'react' in desc and not any(k in desc for k in ['terraform', 'kubernetes', 'aws', 'ci/cd', 'docker', 'infrastructure', 'ansible']):
            return True, "Mismatched title DevOps and description React"
        if 'mobile' in title and 'qa' in desc and 'test automation' in desc and 'career has been entirely in qa' in desc:
            return True, "Mismatched title Mobile and description QA"
            
    # 6. Startup foundation date outlier
    for j in history:
        company = j.get('company', '').lower()
        start_date = j.get('start_date')
        if start_date:
            try:
                start_year = int(start_date.split('-')[0])
                for comp_key, f_year in FOUNDATION_YEARS.items():
                    if comp_key in company:
                        if start_year < f_year:
                            return True, f"Worked at {j.get('company')} in {start_year} before it was founded in {f_year}"
            except:
                pass
                
    return False, ""

def evaluate_candidate(cand):
    honeypot, hp_reason = is_honeypot(cand)
    if honeypot:
        return None, f"Honeypot: {hp_reason}"
        
    profile = cand.get('profile', {})
    skills = cand.get('skills', [])
    history = cand.get('career_history', [])
    signals = cand.get('redrob_signals', {})
    
    yoe = profile.get('years_of_experience', 0)
    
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
        
    has_product = False
    all_service = True
    company_durations = []
    
    for j in history:
        comp = j.get('company', '').lower()
        dur = j.get('duration_months', 0)
        is_service = any(sc in comp for sc in SERVICES_COMPANIES)
        if not is_service:
            has_product = True
            all_service = False
        company_durations.append(dur)
        
    if all_service:
        return None, "Only worked at consulting firms"
        
    avg_duration = sum(company_durations) / len(company_durations) if company_durations else 0
    title_chaser_penalty = 1.0
    if len(company_durations) >= 3 and avg_duration < 18:
        title_chaser_penalty = 0.7
        
    loc = profile.get('location', '').lower() + ", " + profile.get('country', '').lower()
    in_preferred_city = any(city in loc for city in ['pune', 'noida', 'delhi', 'ncr', 'hyderabad', 'mumbai', 'gurgaon', 'ghaziabad', 'faridabad'])
    in_india = 'india' in loc
    in_tier1_city = in_preferred_city or any(city in loc for city in ['bangalore', 'chennai', 'kolkata'])
    
    if in_preferred_city:
        loc_score = 1.0
    elif in_tier1_city:
        loc_score = 0.9 if signals.get('willing_to_relocate') else 0.7
    elif in_india:
        loc_score = 0.7 if signals.get('willing_to_relocate') else 0.4
    else:
        loc_score = 0.2 if signals.get('willing_to_relocate') else 0.05
        
    if loc_score <= 0.1:
        return None, "Outside India and unwilling to relocate"
        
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
    has_eval_experience = any(kw in full_text for kw in eval_keywords)
    
    skill_score = 0.0
    if has_embeddings: skill_score += 0.25
    if has_vector_db: skill_score += 0.25
    if has_python: skill_score += 0.15
    if has_eval_experience: skill_score += 0.20
    
    nice_to_haves = ['lora', 'qlora', 'peft', 'xgboost', 'learning-to-rank', 'distributed systems', 'inference optimization']
    nice_matches = sum(1 for sk in nice_to_haves if sk in skill_names or sk in full_text)
    skill_score += min(0.15, nice_matches * 0.05)
    
    if not (has_embeddings or has_vector_db or has_eval_experience):
        return None, "No core ML/retrieval/eval skills"
        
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
    
    notice = signals.get('notice_period_days', 90)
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
        
    last_active = parse_date(signals.get('last_active_date'))
    if last_active:
        days_since_active = (REF_DATE - last_active).days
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
        
    resp_rate = signals.get('recruiter_response_rate', 0)
    if resp_rate >= 0.6:
        resp_mult = 1.0
    elif resp_rate >= 0.3:
        resp_mult = 0.8
    else:
        resp_mult = 0.5
        
    behavioral_score = notice_mult * active_mult * resp_mult
    
    bonus = 0.0
    if signals.get('open_to_work_flag'): bonus += 0.05
    if signals.get('github_activity_score', -1) > 40: bonus += 0.05
    if signals.get('saved_by_recruiters_30d', 0) > 2: bonus += 0.05
    
    base_score = (yoe_score * 0.25) + (skill_score * 0.45) + (loc_score * 0.15) + (behavioral_score * 0.15) + bonus
    final_score = base_score * title_chaser_penalty * cv_speech_penalty * langchain_penalty * research_penalty
    final_score = max(0.0, min(1.0, final_score))
    
    reasoning = generate_reasoning(cand, yoe, has_embeddings, has_vector_db, has_eval_experience, in_preferred_city, notice, has_product)
    
    return final_score, reasoning

def generate_reasoning(cand, yoe, has_embeddings, has_vector_db, has_eval, in_pref, notice, has_product):
    profile = cand.get('profile', {})
    current_title = profile.get('current_title', 'AI Engineer')
    current_comp = profile.get('current_company', '')
    
    techs = []
    if has_embeddings:
        techs.append("dense embedding retrieval")
    if has_vector_db:
        techs.append("vector database indexing")
    if has_eval:
        techs.append("ranking evaluation frameworks")
        
    tech_phrase = " and ".join(techs) if techs else "applied machine learning"
    background = f"current {current_title} at {current_comp}" if current_comp else f"{current_title} with a product company background"
    
    sentence1 = f"Candidate is a {background} with {yoe:.1f} years of experience specializing in {tech_phrase}."
    pref_city_str = "preferred Pune/Noida region" if in_pref else "willing to relocate to a target hybrid office"
    notice_str = f"an immediate {notice}-day notice period" if notice <= 30 else f"a notice period of {notice} days"
    sentence2 = f"They are based in the {pref_city_str} with {notice_str}."
    
    return f"{sentence1} {sentence2}"

def init_db(db_path):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS candidates (
        candidate_id TEXT PRIMARY KEY,
        name TEXT,
        headline TEXT,
        summary TEXT,
        location TEXT,
        country TEXT,
        years_of_experience REAL,
        current_title TEXT,
        current_company TEXT,
        is_honeypot INTEGER,
        honeypot_reason TEXT,
        base_score REAL,
        base_reasoning TEXT,
        notice_period_days INTEGER,
        willing_to_relocate INTEGER,
        last_active_date TEXT,
        recruiter_response_rate REAL,
        github_activity_score REAL,
        raw_json TEXT
    )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_yoe ON candidates(years_of_experience)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_score ON candidates(base_score)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_honeypot ON candidates(is_honeypot)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_notice ON candidates(notice_period_days)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_location ON candidates(location)")
    conn.commit()
    return conn

def main():
    # Attempt to locate candidates.jsonl in multiple candidate paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates_file = os.path.join(script_dir, "..", "database", "candidates.jsonl")
    db_path = os.path.join(script_dir, "..", "database", "candidates.db")
    
    # Fallback to challenge directory paths
    challenge_dir = "d:/india-runs/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge"
    if not os.path.exists(candidates_file):
        candidates_file = os.path.join(challenge_dir, "candidates.jsonl")
        db_path = os.path.join(challenge_dir, "candidates.db")
        
    if not os.path.exists(candidates_file):
        print(f"Error: candidates.jsonl not found in database or challenge path.")
        sys.exit(1)
        
    print(f"Initializing database: {db_path}")
    conn = init_db(db_path)
    cursor = conn.cursor()
    
    print(f"Reading candidates from {candidates_file} and ingesting...")
    
    count = 0
    inserted = 0
    batch = []
    
    start_time = datetime.now()
    
    with open(candidates_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            
            try:
                cand = json.loads(line)
                count += 1
                
                honeypot, hp_reason = is_honeypot(cand)
                score = 0.0
                reasoning = ""
                if not honeypot:
                    eval_res = evaluate_candidate(cand)
                    if eval_res[0] is not None:
                        score, reasoning = eval_res
                    else:
                        score = 0.0
                        reasoning = eval_res[1]
                else:
                    score = 0.0
                    reasoning = f"Excluded: Honeypot ({hp_reason})"
                    
                profile = cand.get('profile', {})
                signals = cand.get('redrob_signals', {})
                
                batch.append((
                    cand.get('candidate_id'),
                    profile.get('anonymized_name'),
                    profile.get('headline'),
                    profile.get('summary'),
                    profile.get('location'),
                    profile.get('country'),
                    profile.get('years_of_experience', 0.0),
                    profile.get('current_title'),
                    profile.get('current_company'),
                    1 if honeypot else 0,
                    hp_reason if honeypot else None,
                    score,
                    reasoning,
                    signals.get('notice_period_days', 90),
                    1 if signals.get('willing_to_relocate') else 0,
                    signals.get('last_active_date'),
                    signals.get('recruiter_response_rate', 0.0),
                    signals.get('github_activity_score', -1.0),
                    json.dumps(cand)
                ))
                
                if len(batch) >= 2000:
                    cursor.executemany("""
                    INSERT OR REPLACE INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, batch)
                    conn.commit()
                    inserted += len(batch)
                    batch = []
                    
                    elapsed = (datetime.now() - start_time).total_seconds()
                    print(f"Processed {count} lines. Ingested {inserted} candidates. (Rate: {inserted/elapsed:.1f}/sec)")
                    
            except Exception as e:
                pass
                
        if batch:
            cursor.executemany("""
            INSERT OR REPLACE INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, batch)
            conn.commit()
            inserted += len(batch)
            
    conn.close()
    
    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\nCompleted! Ingested {inserted} / {count} candidates into {db_path} in {elapsed:.2f} seconds.")

if __name__ == '__main__':
    main()
