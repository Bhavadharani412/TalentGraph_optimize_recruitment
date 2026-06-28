#!/usr/bin/env python3
"""
Intelligent Candidate Discovery & Ranking for Senior AI Engineer - Founding Team
Redrob Data & AI Challenge
"""

import json
import os
import sys
import argparse
from datetime import datetime
import csv

# Reference date for activity calculations (hackathon dataset current date)
REF_DATE = datetime(2026, 6, 28)

# Startup foundation years to filter out impossible candidate work history (honeypots)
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

# Massive service/consulting companies to filter out services-only candidates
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
    """
    Returns (True, reason) if candidate is a honeypot (has subtly impossible profiles), 
    otherwise (False, "").
    """
    profile = cand.get('profile', {})
    skills = cand.get('skills', [])
    history = cand.get('career_history', [])
    yoe = profile.get('years_of_experience', 0)
    
    # 1. Zero duration expert/advanced skills (classic trap)
    zero_dur_expert = sum(1 for s in skills if s.get('duration_months', 0) == 0 and s.get('proficiency') in ['expert', 'advanced'])
    if zero_dur_expert >= 3:
        return True, f"Zero duration expert/advanced skills: {zero_dur_expert}"
        
    # 2. Skill duration exceeds total experience (impossible)
    for s in skills:
        dur = s.get('duration_months', 0)
        if dur > (yoe * 12 + 24) and yoe > 0:
            return True, f"Skill duration {dur} months exceeds YOE {yoe} years"
            
    # 3. Discrepancy in job dates vs duration (impossible timeline)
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
                
    # 4. Total YOE discrepancy (impossible experience sum)
    total_history_months = sum(j.get('duration_months', 0) for j in history)
    total_history_years = total_history_months / 12.0
    if abs(yoe - total_history_years) > 3.0:
        return True, f"YOE discrepancy: profile YOE {yoe} vs career history {total_history_years:.2f}"
        
    # 5. Career history mismatches (e.g. title is DevOps but description is React/Frontend, etc.)
    for j in history:
        title = j.get('title', '').lower()
        desc = j.get('description', '').lower()
        if 'devops' in title and 'react' in desc and not any(k in desc for k in ['terraform', 'kubernetes', 'aws', 'ci/cd', 'docker', 'infrastructure', 'ansible']):
            return True, "Mismatched title DevOps and description React"
        if 'mobile' in title and 'qa' in desc and 'test automation' in desc and 'career has been entirely in qa' in desc:
            return True, "Mismatched title Mobile and description QA"
            
    # 6. Startup foundation date outlier (worked at startup before it was founded)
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
    """
    Evaluates and scores a candidate. Returns (score, reasoning) if valid, or (None, reason) if excluded.
    """
    # Filter honeypots first
    honeypot, hp_reason = is_honeypot(cand)
    if honeypot:
        return None, f"Honeypot: {hp_reason}"
        
    profile = cand.get('profile', {})
    skills = cand.get('skills', [])
    history = cand.get('career_history', [])
    signals = cand.get('redrob_signals', {})
    
    yoe = profile.get('years_of_experience', 0)
    
    # 1. Experience Level (target 5-9 years, ideal 6-8)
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
        
    # 2. Company Background: Services-only exclusion and Title-Chaser checks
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
        
    # Title-chaser check: company switching every 1.5 years on average (18 months)
    avg_duration = sum(company_durations) / len(company_durations) if company_durations else 0
    title_chaser_penalty = 1.0
    if len(company_durations) >= 3 and avg_duration < 18:
        title_chaser_penalty = 0.7
        
    # 3. Location and Relocation preference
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
        # Outside India
        loc_score = 0.2 if signals.get('willing_to_relocate') else 0.05
        
    if loc_score <= 0.1:
        return None, "Outside India and unwilling to relocate"
        
    # 4. Skills Match
    skill_names = {s['name'].lower(): s for s in skills}
    
    # Required: Embeddings-based retrieval
    embeddings_skills = ['sentence transformers', 'embeddings', 'semantic search', 'vector search', 'vector representations']
    has_embeddings = any(sk in skill_names for sk in embeddings_skills)
    
    # Required: Vector databases
    vector_db_skills = ['pinecone', 'faiss', 'weaviate', 'milvus', 'qdrant', 'pgvector', 'elasticsearch', 'opensearch']
    has_vector_db = any(sk in skill_names for sk in vector_db_skills)
    
    # Required: Strong Python
    has_python = 'python' in skill_names
    
    # Required: Evaluation (from text description or skills, since NDCG etc are in text)
    full_text = (profile.get('summary', '') + ' ' + profile.get('headline', '')).lower()
    for j in history:
        full_text += ' ' + j.get('description', '').lower()
        
    eval_keywords = ['ndcg', 'mrr', 'map', 'a/b test', 'ab test', 'offline evaluation', 'evaluation framework']
    has_eval_experience = any(kw in full_text for kw in eval_keywords)
    
    # Scoring skills
    skill_score = 0.0
    if has_embeddings: skill_score += 0.25
    if has_vector_db: skill_score += 0.25
    if has_python: skill_score += 0.15
    if has_eval_experience: skill_score += 0.20
    
    # Nice-to-haves
    nice_to_haves = ['lora', 'qlora', 'peft', 'xgboost', 'learning-to-rank', 'distributed systems', 'inference optimization']
    nice_matches = sum(1 for sk in nice_to_haves if sk in skill_names or sk in full_text)
    skill_score += min(0.15, nice_matches * 0.05)
    
    # If they have no core skills at all, skip
    if not (has_embeddings or has_vector_db or has_eval_experience):
        return None, "No core ML/retrieval/eval skills"
        
    # CV/Speech bias check: CV/Speech without NLP/IR
    cv_speech_skills = ['computer vision', 'image classification', 'yolo', 'speech recognition', 'tts', 'diffusion models']
    has_cv_speech = any(sk in skill_names for sk in cv_speech_skills)
    has_nlp_ir = any(sk in skill_names for sk in ['nlp', 'information retrieval', 'semantic search', 'rag']) or has_embeddings or has_vector_db
    
    cv_speech_penalty = 1.0
    if has_cv_speech and not has_nlp_ir:
        cv_speech_penalty = 0.5
        
    # LangChain-only check: LangChain/RAG with no pre-LLM ML
    has_langchain_rag = any(sk in skill_names for sk in ['langchain', 'rag'])
    has_pre_llm_ml = any(sk in skill_names for sk in ['machine learning', 'deep learning', 'nlp', 'sentence transformers', 'tensorflow', 'pytorch', 'scikit-learn']) or (yoe > 4.0 and any(kw in full_text for kw in ['scikit-learn', 'xgboost', 'pytorch', 'tensorflow']))
    
    langchain_penalty = 1.0
    if has_langchain_rag and not has_pre_llm_ml:
        langchain_penalty = 0.5
        
    # Pure research check: Current title is researcher/scientist and summary is very academic
    current_title = profile.get('current_title', '').lower()
    is_pure_research = ('researcher' in current_title or 'scientist' in current_title or 'academic' in current_title or 'postdoc' in current_title) and not any(kw in current_title for kw in ['engineer', 'developer', 'lead', 'manager'])
    research_penalty = 0.5 if is_pure_research else 1.0
    
    # 5. Availability & Behavioral Signals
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
        
    # Last active date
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
            active_mult = 0.2  # major activity penalty
    else:
        active_mult = 0.5
        
    # Recruiter response rate
    resp_rate = signals.get('recruiter_response_rate', 0)
    if resp_rate >= 0.6:
        resp_mult = 1.0
    elif resp_rate >= 0.3:
        resp_mult = 0.8
    else:
        resp_mult = 0.5
        
    # Combined behavioral score
    behavioral_score = notice_mult * active_mult * resp_mult
    
    # Small bonuses for positive signals
    bonus = 0.0
    if signals.get('open_to_work_flag'): bonus += 0.05
    if signals.get('github_activity_score', -1) > 40: bonus += 0.05
    if signals.get('saved_by_recruiters_30d', 0) > 2: bonus += 0.05
    
    # Calculate final score
    base_score = (yoe_score * 0.25) + (skill_score * 0.45) + (loc_score * 0.15) + (behavioral_score * 0.15) + bonus
    final_score = base_score * title_chaser_penalty * cv_speech_penalty * langchain_penalty * research_penalty
    
    # Clip final score to [0, 1]
    final_score = max(0.0, min(1.0, final_score))
    
    # Generate specific reasoning based on actual candidate details
    reasoning = generate_reasoning(cand, yoe, has_embeddings, has_vector_db, has_eval_experience, in_preferred_city, notice, has_product)
    
    return final_score, reasoning

def generate_reasoning(cand, yoe, has_embeddings, has_vector_db, has_eval, in_pref, notice, has_product):
    """
    Generates a personalized, factual 1-2 sentence reasoning without templates or placeholders.
    """
    profile = cand.get('profile', {})
    current_title = profile.get('current_title', 'AI Engineer')
    current_comp = profile.get('current_company', '')
    
    # 1. State their experience, current title, and key technical capabilities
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
    
    # 2. Address notice period, location preference, and willingness to relocate
    pref_city_str = "preferred Pune/Noida region" if in_pref else "willing to relocate to a target hybrid office"
    notice_str = f"an immediate {notice}-day notice period" if notice <= 30 else f"a notice period of {notice} days"
    
    sentence2 = f"They are based in the {pref_city_str} with {notice_str}."
    
    return f"{sentence1} {sentence2}"

def main():
    parser = argparse.ArgumentParser(description="Rank candidates for Senior AI Engineer")
    parser.add_argument("--candidates", default="candidates.jsonl", help="Path to candidates jsonl file")
    parser.add_argument("--out", default="submission.csv", help="Path to output submission CSV file")
    args = parser.parse_args()
    
    print(f"Reading candidates from: {args.candidates}")
    results = []
    
    if not os.path.exists(args.candidates):
        print(f"Error: Candidate file {args.candidates} does not exist.")
        sys.exit(1)
        
    count = 0
    with open(args.candidates, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                cand = json.loads(line)
                count += 1
                
                res = evaluate_candidate(cand)
                if res[0] is not None:
                    score, reasoning = res
                    results.append({
                        'candidate_id': cand.get('candidate_id'),
                        'score': score,
                        'reasoning': reasoning
                    })
            except Exception as e:
                # Silently skip bad JSON lines
                pass
                
            if count % 20000 == 0:
                print(f"Processed {count} lines...")
                
    print(f"Total candidates evaluated: {count}")
    print(f"Total valid candidates (non-honeypots): {len(results)}")
    
    # Sort candidates by rounded score descending. In case of tie, sort by candidate_id ascending.
    results.sort(key=lambda x: (-round(x['score'], 4), x['candidate_id']))
    
    # Take top 100
    top_100 = results[:100]
    
    # Output to CSV
    print(f"Writing top 100 candidates to: {args.out}")
    with open(args.out, 'w', encoding='utf-8', newline='') as csvfile:
        fieldnames = ['candidate_id', 'rank', 'score', 'reasoning']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for idx, item in enumerate(top_100, 1):
            writer.writerow({
                'candidate_id': item['candidate_id'],
                'rank': idx,
                'score': round(item['score'], 4),
                'reasoning': item['reasoning']
            })
            
    print("Done! Submission CSV generated successfully.")

if __name__ == '__main__':
    main()
