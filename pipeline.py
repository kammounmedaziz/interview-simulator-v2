"""
Core pipeline logic for AI Technical Interviewer.
Contains LLM chains, file processing functions, and business logic.
All Gradio UI code is in gradio_interface.py
"""

import time
from datetime import datetime
import logging
import requests
from pypdf import PdfReader
from docx import Document
import random
import json
import subprocess
import sys
from datetime import datetime
import os

LOG = logging.getLogger(__name__)

# --- Global Constants ---
NUM_QUESTIONS = 5  # Changed from 10 to 5
MAX_QUIZ_SKILLS = 5

class LLMClient:
    """Simple synchronous LLM client for LM Studio (Qwen).

    This mirrors the approach used in `cv_matcher/api/main.py` but provides a
    blocking `generate` method so the rest of the pipeline can remain
    synchronous and compatible with the existing Gradio UI.
    """

    def __init__(self, lm_studio_host: str = "http://localhost:1234"):
        self.base = lm_studio_host.rstrip('/')
        self.models_url = f"{self.base}/v1/models"
        self.chat_url = f"{self.base}/v1/chat/completions"
        self.provider = None
        try:
            r = requests.get(self.models_url, timeout=2)
            if r.status_code == 200:
                self.provider = 'lm_studio'
                LOG.info(f"✅ LM Studio connected at {self.base}")
        except Exception:
            LOG.warning("⚠ No LLM provider configured - using fallback mode")

    def generate(self, prompt: str, max_tokens: int = 2000, model: str = "qwen2.5-vl-7b-instruct") -> str:
        """Synchronous generate call to LM Studio. Returns the assistant content."""
        if self.provider != 'lm_studio':
            return self._mock_response(prompt)

        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": "You are a helpful AI assistant for technical interviewing and skills evaluation."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": max_tokens,
                "temperature": 0.7
            }
            resp = requests.post(self.chat_url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            LOG.error(f"LM Studio error: {e}")
            return self._mock_response(prompt)

    def _mock_response(self, prompt: str) -> str:
        # Simple deterministic fallback for a few known prompts
        if "extract a comma-separated list" in prompt.lower() or "extract" in prompt.lower():
            return "python, fastapi, sql, docker, aws"
        if "generate one, and only one" in prompt.lower() or "generate one" in prompt.lower():
            return "Explain the difference between synchronous and asynchronous programming in Python and provide an example where async is preferable."
        if "score:" in prompt.lower() and "justification:" in prompt.lower():
            return "Score: 7\nJustification: The answer demonstrates solid understanding but missed a few edge cases.\nProficiency: Intermediate"
        return "Response generated"

# Initialize client
llm_client = LLMClient()

# --- Define prompt templates as plain-format strings and small wrapper functions ---

def skill_extraction_chain(params: dict) -> str:
    resume_text = params.get('resume_text', '')
    job_description = params.get('job_description', '')
    prompt = (
        "You are an expert at identifying core technical skills from resume content and matching them with job requirements. "
        "Read the following resume and job description, then extract a comma-separated list of 5-10 key technical skills "
        "that are most relevant for this specific job and present in the candidate's resume. "
        "Only list the skills, do not add any other text. If no relevant technical skills are found, return 'No skills found'.\n\n"
        f"Resume Content: {resume_text}\n\n"
        f"Job Description: {job_description}"
    )
    return llm_client.generate(prompt, max_tokens=300)


def question_chain(params: dict) -> str:
    skill = params.get('skill', '')
    history = params.get('history', '') or ''
    prompt = (
        "You are an expert technical interviewer whose primary goal is to validate a candidate's stated skills. "
        "Generate one, and only one, clear, concise, and challenging interview question about the following skill: {skill}. "
        "The question should aim to uncover deep understanding and practical application. "
        "Do not provide any preamble or explanation, just the question itself.\n\n"
    ).format(skill=skill)
    if history:
        prompt += f"Previously asked questions:\n{history}\nDo not repeat them.\n"
    return llm_client.generate(prompt, max_tokens=200)


def evaluation_chain(params: dict) -> str:
    question = params.get('question', '')
    answer = params.get('answer', '')
    prompt = (
        "You are an expert technical interviewer. Your task is to evaluate a candidate's answer for accuracy and depth.\n\n"
        f"Original Question: {question}\n\n"
        f"Candidate's Answer: {answer}\n\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. Provide a score from 1 to 10.\n"
        "2. Give a brief, constructive justification for the score.\n"
        "3. Infer the proficiency level: Beginner, Intermediate, or Advanced.\n\n"
        "IMPORTANT: Format EXACTLY as:\n"
        "Score: [number from 1-10]\nJustification: [text]\nProficiency: [Beginner/Intermediate/Advanced]\n"
    )
    return llm_client.generate(prompt, max_tokens=300)


def advice_chain(params: dict) -> str:
    results_summary = params.get('results_summary', '')
    overall_impression = params.get('overall_impression', '')
    tested_skills = params.get('tested_skills', '')
    conversation_history = params.get('conversation_history', '')
    prompt = (
        "You are an expert career coach and technical mentor. Based on the FULL CONVERSATION HISTORY and interview results, "
        "provide personalized advice to the candidate. The goal is to help them understand if they accurately represent their skills in their CV/resume, "
        "and how they can improve in specific areas.\n\n"
        f"Interview Results:\n{results_summary}\n\n"
        f"Overall Impression of Skills:\n{overall_impression}\n\n"
        f"Skills Actually Tested:\n{tested_skills}\n\n"
        f"Full Conversation History:\n{conversation_history}\n\n"
        "CRITICAL: ONLY discuss the skills listed in 'Skills Actually Tested'. Do NOT mention others. Be constructive and provide concrete improvement steps.\n"
    )
    return llm_client.generate(prompt, max_tokens=1000)

# Custom exception for LLM connectivity problems
class LLMUnavailableError(Exception):
    pass


def safe_invoke(chain, params):
    """Invoke a callable-based chain/function and convert connectivity errors into LLMUnavailableError.

    Accepts either a callable (our new functions) or an object with an `invoke` method (legacy).
    """
    try:
        if callable(chain):
            return chain(params)
        # Fallback for objects that implement .invoke
        if hasattr(chain, 'invoke'):
            return chain.invoke(params)
        raise TypeError("Provided chain is not callable and has no invoke() method")
    except Exception as e:
        s = str(e)
        if any(k in s for k in ("Connection", "Max retries", "NewConnectionError", "Connection refused", 
                                "Failed to establish a new connection", "ConnectTimeout")):
            raise LLMUnavailableError(s)
        raise

# --- JSON Storage Functions ---
def create_interview_session():
    """Create a new interview session JSON structure."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_data = {
        "session_id": timestamp,
        "created_at": datetime.now().isoformat(),
        "candidate_info": {
            "resume_file": None,
            "job_description_file": None
        },
        "extracted_skills": [],
        "quiz_skills": [],
        "questions_and_answers": [],
        "final_analysis": None
    }
    return session_data, timestamp

def save_session_data(session_data, session_id):
    """Save session data to JSON file."""
    os.makedirs("interview_sessions", exist_ok=True)
    file_path = f"interview_sessions/session_{session_id}.json"
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(session_data, f, indent=2, ensure_ascii=False)
    return file_path

def add_question_to_session(session_data, question_number, skill, question_text):
    """Add a new question to the session data."""
    session_data["questions_and_answers"].append({
        "question_number": question_number,
        "skill": skill,
        "question": question_text,
        "answer": None,
        "evaluation": None,
        "score": None,
        "proficiency": None,
        "justification": None
    })
    return session_data

def update_answer_in_session(session_data, question_number, answer, evaluation, score, proficiency, justification):
    """Update the answer and evaluation for a specific question."""
    for qa in session_data["questions_and_answers"]:
        if qa["question_number"] == question_number:
            qa["answer"] = answer
            qa["evaluation"] = evaluation
            qa["score"] = score
            qa["proficiency"] = proficiency
            qa["justification"] = justification
            break
    return session_data

# --- Final Analysis Function ---
def generate_comprehensive_analysis(session_data):
    """Generate a comprehensive final analysis based on complete session data."""
    
    # Prepare structured data for analysis
    questions_answers = session_data["questions_and_answers"]
    
    # Build detailed context
    interview_context = f"""
CANDIDATE PROFILE:
Resume: {session_data['candidate_info'].get('resume_file', 'N/A')}
Job Description: {session_data['candidate_info'].get('job_description_file', 'N/A')}

SKILLS EXTRACTED FROM RESUME (matching job requirements):
{', '.join(session_data['extracted_skills'])}

SKILLS SELECTED FOR TESTING:
{', '.join(session_data['quiz_skills'])}

COMPLETE INTERVIEW TRANSCRIPT:
"""
    
    for qa in questions_answers:
        interview_context += f"""
---
Question {qa['question_number']} - Skill: {qa['skill']}
Q: {qa['question']}
A: {qa['answer'] if qa['answer'] else 'No answer provided'}

Evaluation:
- Score: {qa['score']}/10
- Proficiency Level: {qa['proficiency']}
- Justification: {qa['justification']}
"""
    
    # Calculate statistics
    total_questions = len(questions_answers)
    total_score = sum(qa['score'] for qa in questions_answers if qa['score'] is not None)
    average_score = total_score / total_questions if total_questions > 0 else 0
    
    # Group by skill
    skill_performance = {}
    for qa in questions_answers:
        skill = qa['skill']
        if skill not in skill_performance:
            skill_performance[skill] = {
                'scores': [],
                'proficiencies': [],
                'questions': []
            }
        skill_performance[skill]['scores'].append(qa['score'])
        skill_performance[skill]['proficiencies'].append(qa['proficiency'])
        skill_performance[skill]['questions'].append(qa['question_number'])
    
    statistics = f"""
PERFORMANCE STATISTICS:
- Total Questions: {total_questions}
- Average Score: {average_score:.2f}/10
- Skills Tested: {len(skill_performance)}

SKILL-BY-SKILL BREAKDOWN:
"""
    
    for skill, perf in skill_performance.items():
        avg_skill_score = sum(perf['scores']) / len(perf['scores'])
        statistics += f"""
{skill}:
  - Questions: {len(perf['scores'])}
  - Average Score: {avg_skill_score:.2f}/10
  - Proficiency Levels: {', '.join(set(perf['proficiencies']))}
"""
    
    # Build a simpler prompt and call the advice_chain / llm_client to generate the full report
    tested_skills_list = ', '.join(skill_performance.keys())

    final_prompt = (
        "You are an expert career coach and technical mentor conducting a comprehensive skills assessment.\n\n"
        f"{interview_context}\n\n"
        f"{statistics}\n\n"
        "CRITICAL: Base your analysis ONLY on the data provided above. ONLY discuss the skills listed in 'Skills Actually Tested'.\n\n"
        f"Skills to discuss: {tested_skills_list}\n\n"
        "STRUCTURE: Start with a short encouraging opening, then provide an overall summary, a skill-by-skill breakdown, concrete improvement steps for skills scoring below 7/10, CV alignment advice, a prioritized action plan, and a motivating closing.\n\n"
        "Be professional, constructive, and avoid inventing facts."
    )

    try:
        # Use the llm_client directly for the comprehensive report to keep compatibility
        final_report = llm_client.generate(final_prompt, max_tokens=1000)
        return final_report
    except Exception as e:
        return f"Error: Could not generate final analysis: {e}"

# --- Helper Functions for File Processing ---
def extract_text_from_json(file_path):
    """Extract text content from a JSON file."""
    text = ""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # Convert JSON to readable text format
            text = json.dumps(data, indent=2)
    except Exception as e:
        print(f"Error reading JSON: {e}")
        return ""
    return text




# --- Launch Gradio Interface ---
if __name__ == "__main__":
    from gradio_interface import demo
    demo.queue().launch()
