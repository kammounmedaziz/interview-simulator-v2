"""
Core pipeline logic for AI Technical Interviewer.
Contains LLM chains, file processing, and business logic.
"""

from langchain_community.llms import Ollama
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
import time
from pypdf import PdfReader
from docx import Document
import random

# --- Global Constants ---
NUM_QUESTIONS = 5  # Changed from 10 to 5
MAX_QUIZ_SKILLS = 5

# --- Initialize LLM ---
llm = Ollama(model="llama3.1", temperature=0.7)

# --- Define the Logic for Extracting Skills ---
# Modified to instruct the LLM to provide relevant and 'testable' skills
skill_extraction_prompt = ChatPromptTemplate.from_template(
    "You are an expert at identifying core technical skills from resume content. "
    "Read the following resume and extract a comma-separated list of 5-10 key technical skills "
    "that are most prominent and suitable for a practical interview assessment. "
    "These should primarily be programming languages, frameworks, tools, databases, or cloud platforms. "
    "Only list the skills, do not add any other text, preambles, or explanations. "
    "If no relevant technical skills are found, return 'No skills found'."
    "Resume Content: {resume_text}"
)
skill_extraction_chain = skill_extraction_prompt | llm | StrOutputParser()

# --- Define the Logic for Generating Questions (Focus on Validation) ---
# Modified to emphasize validation
question_prompt = ChatPromptTemplate.from_template(
    "You are an expert technical interviewer whose primary goal is to validate a candidate's stated skills. "
    "Generate one, and only one, clear, concise, and challenging interview question about the following skill: {skill}. "
    "The question should aim to uncover deep understanding and practical application, "
    "designed to differentiate between a superficial understanding and true proficiency. "
    "Do not provide any preamble or explanation, just the question itself."
    "Here are some questions you have already generated, do not repeat them: {history}"
)
question_chain = question_prompt | llm | StrOutputParser()

# --- Define the Logic for Evaluating Answers ---
evaluation_prompt = ChatPromptTemplate.from_template(
    """You are an expert technical interviewer. Your task is to evaluate a candidate's answer for accuracy and depth.
Original Question: {question}
Candidate's Answer: {answer}
---
Instructions:
1. Assess the technical accuracy, completeness, and depth of the candidate's answer.
2. Provide a score from 1 to 10 (1-3: Poor, 4-6: Basic, 7-8: Good, 9-10: Excellent).
3. Give a brief, constructive justification for the score, highlighting strengths and weaknesses.
4. Based on the answer, infer the candidate's proficiency level for this specific skill (e.g., "Beginner", "Intermediate", "Advanced").
Format your response exactly as follows:
Score: [Your score]
Justification: [Your justification]
Proficiency: [Inferred proficiency level]
"""
)
evaluation_chain = evaluation_prompt | llm | StrOutputParser()

# --- Define the Logic for Providing Final Advice ---
advice_prompt = ChatPromptTemplate.from_template(
    """You are an expert career coach and technical mentor.
Based on the following interview results, provide personalized advice to the candidate.
The goal is to help them understand if they accurately represent their skills in their CV/resume,
and how they can improve in specific areas.

Interview Results:
{results_summary}

Overall Impression of Skills (based on answers vs. CV claim):
{overall_impression}

---
Instructions:
1. Start with an encouraging opening.
2. Briefly summarize areas where the candidate performed well and where there might be discrepancies between their CV claims and interview performance.
3. For skills where proficiency seemed lower than expected (e.g., scored below 7 or inferred as "Beginner" / "Intermediate" when more was implied), provide specific, actionable advice on how to improve. Suggest resources, project ideas, or study areas.
4. If a candidate consistently scored low on a skill prominent in their resume, gently suggest reconsidering its prominence or dedicating significant effort to improvement.
5. Conclude with motivating remarks.
"""
)
advice_chain = advice_prompt | llm | StrOutputParser()

# Custom exception for LLM connectivity problems
class LLMUnavailableError(Exception):
    pass


def safe_invoke(chain, params):
    """Invoke a chain and convert connection-type errors into LLMUnavailableError.

    Returns the chain output string or raises LLMUnavailableError when the underlying
    call fails due to connection/refused/max-retries errors. Other exceptions are
    re-raised for normal handling.
    """
    try:
        return chain.invoke(params)
    except Exception as e:
        s = str(e)
        # Heuristics to detect connection problems from various clients
        if any(k in s for k in ("Connection", "Max retries", "NewConnectionError", "Connection refused", "Failed to establish a new connection", "ConnectTimeout")):
            raise LLMUnavailableError(s)
        raise

# --- Helper Functions for File Processing ---
def extract_text_from_pdf(file_path):
    text = ""
    try:
        reader = PdfReader(file_path)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return ""
    return text

def extract_text_from_docx(file_path):
    text = ""
    try:
        doc = Document(file_path)
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
    except Exception as e:
        print(f"Error reading DOCX: {e}")
        return ""
    return text
    gr.Markdown("# 🤖 AI Technical Interviewer & Skill Validator")
    gr.Markdown("Upload your CV/Resume. We will extract key skills and quiz you to validate your proficiency. "
                "Receive personalized feedback and guidance to enhance your skills and CV accuracy.")

    # State variables
    extracted_skills_state = gr.State([]) # All skills extracted
    quiz_skills_state = gr.State([])      # Skills chosen for this specific quiz
    question_list_state = gr.State([])
    question_index_state = gr.State(0)
    interview_results_state = gr.State([]) # To store score, justification, proficiency for each question

    # --- Upload Interface ---
    with gr.Column(visible=True) as upload_area:
        gr.Markdown("## Upload CV/Resume")
        file_upload = gr.File(label="Upload your CV or Resume (PDF or DOCX)", file_types=[".pdf", ".docx"])
        start_validation_btn = gr.Button("Start Skill Validation Quiz")
        upload_processing_message = gr.Markdown(visible=False)

    # --- Interview Area ---
    with gr.Column(visible=False) as interview_area:
        gr.Markdown("## Skill Validation Quiz")
        skill_being_quizzed_label = gr.Markdown("") # To show which skill the question is about
        progress_label = gr.Markdown(f"### Question 1 / {NUM_QUESTIONS}")
        question_output = gr.Textbox(label="Interview Question", interactive=False, lines=3)
        answer_input = gr.Textbox(label="Your Answer", lines=5)
        with gr.Row():
            evaluate_btn = gr.Button("Evaluate My Answer")
            next_question_btn = gr.Button("Next Question")

        evaluation_output = gr.Textbox(label="Score and Feedback", interactive=False, lines=6) # Increased lines for more detail

    # --- Results and Advice Area ---
    with gr.Column(visible=False) as results_area:
        gr.Markdown("## Quiz Results & Personalized Advice")
        overall_results_display = gr.DataFrame(headers=["Question", "Skill", "Your Answer", "Score", "Proficiency"],
                                               datatype=["str", "str", "str", "number", "str"],
                                               value=[], wrap=True)
        advice_output = gr.Textbox(label="Your Skill Development Advice", interactive=False, lines=15)
        restart_btn = gr.Button("Start New Validation")

    # --- Define the Interface Logic ---
def process_and_start_quiz(file_obj):
    """Process uploaded resume and generate quiz questions."""
    if file_obj is None:
        yield {'error': "Please upload a file.", 'success': False}
        return

    filepath = file_obj.name
    resume_text = ""
    if filepath.endswith(".pdf"):
        resume_text = extract_text_from_pdf(filepath)
    elif filepath.endswith(".docx"):
        resume_text = extract_text_from_docx(filepath)
    else:
        yield {'error': "Unsupported file type. Please upload a PDF or DOCX.", 'success': False}
        return

    if not resume_text.strip():
        yield {'error': "Could not extract text from the document. Please ensure it's not an image-only PDF.", 'success': False}
        return

    yield {'status': "Analyzing resume and generating quiz, please wait...", 'success': None}

    try:
            # Use safe_invoke to catch connectivity issues with the LLM server
            extracted_skills_str = safe_invoke(skill_extraction_chain, {"resume_text": resume_text})
            extracted_skills = [s.strip() for s in extracted_skills_str.split(',') if s.strip()]
            extracted_skills = sorted(list(set(extracted_skills))) # Unique and sorted

            if not extracted_skills or extracted_skills == ['No skills found']:
                yield {
                    upload_processing_message: gr.update(value="<p style='color:orange;'>No significant technical skills were found in your resume. Please try another document.</p>", visible=True),
                    start_validation_btn: gr.update(interactive=True),
                    file_upload: gr.update(interactive=True),
                    upload_area: gr.update(visible=True),
                    interview_area: gr.update(visible=False)
                }
                return

            # Select skills for the quiz (randomly if more than MAX_QUIZ_SKILLS)
            quiz_skills = []
            if len(extracted_skills) > MAX_QUIZ_SKILLS:
                quiz_skills = random.sample(extracted_skills, MAX_QUIZ_SKILLS)
            else:
                quiz_skills = extracted_skills

            # Generate questions, cycling through the chosen quiz skills
            questions = []
            question_skill_map = [] # To store which skill each question is for
            for i in range(NUM_QUESTIONS):
                skill_for_question = quiz_skills[i % len(quiz_skills)]

                # Get history of questions for the *same skill* to avoid repeats
                history_for_skill = [q for q, s in question_skill_map if s == skill_for_question]
                try:
                    new_question = safe_invoke(question_chain, {"skill": skill_for_question, "history": "\n".join(history_for_skill)})
                except LLMUnavailableError as le:
                    # Propagate a user-facing error to the UI
                    yield {
                        upload_processing_message: gr.update(value=f"<p style='color:red;'>LLM server unreachable: {le}. Please ensure the Ollama server is running at localhost:11434.</p>", visible=True),
                        start_validation_btn: gr.update(interactive=True),
                        file_upload: gr.update(interactive=True)
                    }
                    return

                questions.append(new_question)
                question_skill_map.append((new_question, skill_for_question))
                time.sleep(0.1) # Small delay to avoid rate-limiting issues if any

            yield {
                extracted_skills_state: extracted_skills,
                quiz_skills_state: quiz_skills,
                question_list_state: question_skill_map,
                question_index_state: 0,
                question_output: questions[0],
                skill_being_quizzed_label: f"**Skill:** {question_skill_map[0][1]}",
                answer_input: "",
                evaluation_output: "",
                progress_label: f"### Question 1 / {NUM_QUESTIONS}",
                upload_area: gr.update(visible=False),
                interview_area: gr.update(visible=True),
                next_question_btn: gr.update(visible=True, interactive=False),
                evaluate_btn: gr.update(interactive=True),
                start_validation_btn: gr.update(value="Start Skill Validation Quiz", interactive=True),
                file_upload: gr.update(interactive=True),
                interview_results_state: [] # Clear previous results
            }
        except Exception as e:
            yield {
                upload_processing_message: gr.update(value=f"<p style='color:red;'>An error occurred: {e}</p>", visible=True),
                start_validation_btn: gr.update(interactive=True),
                file_upload: gr.update(interactive=True)
            }

    def evaluate_the_answer(question_skill_map, index, answer, current_results):
        current_question_text, current_skill = question_skill_map[index]

        if not answer.strip():
            evaluation = "Score: 0\nJustification: No answer was provided.\nProficiency: Beginner"
        else:
            try:
                evaluation = safe_invoke(evaluation_chain, {"question": current_question_text, "answer": answer})
            except LLMUnavailableError as le:
                # Return a friendly evaluation stating the LLM is unreachable
                evaluation = f"Score: 0\nJustification: LLM unavailable: {le}. Could not evaluate the answer.\nProficiency: Unknown"
        
        # Parse the evaluation string to extract components
        try:
            score_line = next((line for line in evaluation.split('\n') if line.startswith('Score:')), "Score: 0")
            justification_line = next((line for line in evaluation.split('\n') if line.startswith('Justification:')), "Justification: N/A")
            proficiency_line = next((line for line in evaluation.split('\n') if line.startswith('Proficiency:')), "Proficiency: N/A")

            score = int(score_line.split(':')[1].strip())
            justification = justification_line.split(':', 1)[1].strip()
            proficiency = proficiency_line.split(':')[1].strip()
        except (IndexError, ValueError) as e:
            # Handle cases where the LLM doesn't follow the format perfectly
            score = 0
            justification = f"Could not parse evaluation: {evaluation}"
            proficiency = "Unknown"


        # Store results
        current_results.append({
            'Question': current_question_text,
            'Skill': current_skill,
            'Candidate_Answer': answer if answer.strip() else "No answer provided.",
            'Score': score,
            'Justification': justification,
            'Proficiency': proficiency
        })
        
        return {
            evaluation_output: gr.update(value=evaluation),
            interview_results_state: current_results,
            evaluate_btn: gr.update(interactive=False), # Disable after evaluating
            next_question_btn: gr.update(interactive=True) # Enable next question
        }

    def show_next_question(question_skill_map, index, current_results):
        new_index = index + 1
        
        if new_index >= len(question_skill_map):
            # Quiz complete, transition to results
            overall_summary = ""
            overall_impression = ""
            if current_results:
                results_text = "--- Individual Question Results ---\n\n"
                total_score = 0
                skill_scores = {} # {skill: [scores]}
                for q_num, res in enumerate(current_results):
                    question, skill = question_skill_map[q_num]
                    score = int(res['Score'])
                    proficiency = res['Proficiency']
                    results_text += f"Question {q_num + 1} (Skill: {skill}):\n"
                    results_text += f"  Score: {score}/10, Proficiency: {proficiency}\n"
                    results_text += f"  Justification: {res['Justification']}\n\n"
                    
                    total_score += score
                    skill_scores.setdefault(skill, []).append(score)

                avg_score = total_score / len(current_results)
                
                overall_summary = f"Total Questions: {len(current_results)}\n"
                overall_summary += f"Average Score: {avg_score:.2f}/10\n\n"
                overall_summary += results_text

                # Generate an overall impression for the advice chain
                if avg_score >= 8:
                    overall_impression = "The candidate demonstrated strong proficiency across most skills, suggesting accurate representation in the CV."
                elif avg_score >= 6:
                    overall_impression = "The candidate showed foundational knowledge, but areas for deeper understanding were apparent. Some skills might be slightly overrepresented."
                else:
                    overall_impression = "The candidate struggled with several questions, indicating a potential discrepancy between stated skills in the CV and actual practical proficiency. Significant improvement is needed in multiple areas."
                
                # Check for specific skill discrepancies
                for skill, scores in skill_scores.items():
                    avg_skill_score = sum(scores) / len(scores)
                    if avg_skill_score < 5: # Threshold for low proficiency
                        overall_impression += f" Specifically, performance in '{skill}' was notably weak, suggesting this skill might be overstated or requires significant development."
                    elif avg_skill_score < 7:
                        overall_impression += f" Performance in '{skill}' was foundational, indicating room for growth to meet expected proficiency levels."

            try:
                advice = safe_invoke(advice_chain, {"results_summary": overall_summary, "overall_impression": overall_impression})
            except LLMUnavailableError as le:
                advice = f"LLM unavailable: {le}. Could not generate personalized advice."

            # Prepare data for DataFrame
            df_data = []
            for q_num, res in enumerate(current_results):
                question_text, skill_text = question_skill_map[q_num]
                df_data.append([
                    question_text,
                    skill_text,
                    res['Candidate_Answer'], # Access the stored candidate answer
                    int(res['Score']),
                    res['Proficiency']
                ])

            return {
                interview_area: gr.update(visible=False),
                results_area: gr.update(visible=True),
                overall_results_display: df_data,
                advice_output: advice,
                question_index_state: new_index
            }

        question_text, skill_text = question_skill_map[new_index]
        return {
            question_index_state: new_index,
            question_output: question_text,
            skill_being_quizzed_label: f"**Skill:** {skill_text}",
            progress_label: f"### Question {new_index + 1} / {NUM_QUESTIONS}",
            answer_input: "",
            evaluation_output: "",
            evaluate_btn: gr.update(interactive=True), # Re-enable evaluate for new question
            next_question_btn: gr.update(interactive=False) # Disable until answer is evaluated
        }

    def restart_application():
        return {
            upload_area: gr.update(visible=True),
            interview_area: gr.update(visible=False),
            results_area: gr.update(visible=False),
            file_upload: None,
            upload_processing_message: gr.update(visible=False),
            extracted_skills_state: [],
            quiz_skills_state: [],
            question_list_state: [],
            question_index_state: 0,
            interview_results_state: [],
            question_output: "",
            skill_being_quizzed_label: "",
            answer_input: "",
            evaluation_output: "",
            progress_label: f"### Question 1 / {NUM_QUESTIONS}",
            start_validation_btn: gr.update(interactive=True, value="Start Skill Validation Quiz"),
            next_question_btn: gr.update(visible=True, interactive=False),
            evaluate_btn: gr.update(interactive=True),
            overall_results_display: gr.update(value=[]),
            advice_output: ""
        }

    # --- Connect the Buttons to the Functions ---
    start_validation_btn.click(
        fn=process_and_start_quiz,
        inputs=[file_upload],
        outputs=[
            upload_processing_message, start_validation_btn, file_upload,
            extracted_skills_state, quiz_skills_state, question_list_state, question_index_state,
            question_output, skill_being_quizzed_label, answer_input, evaluation_output, progress_label,
            upload_area, interview_area, next_question_btn, evaluate_btn, interview_results_state
        ]
    )

    evaluate_btn.click(
        fn=evaluate_the_answer,
        inputs=[question_list_state, question_index_state, answer_input, interview_results_state],
        outputs=[evaluation_output, interview_results_state, evaluate_btn, next_question_btn]
    )

    next_question_btn.click(
        fn=show_next_question,
        inputs=[question_list_state, question_index_state, interview_results_state],
        outputs=[
            question_index_state, question_output, skill_being_quizzed_label, progress_label,
            answer_input, evaluation_output, evaluate_btn, next_question_btn, interview_area, results_area,
            overall_results_display, advice_output
        ]
    )

    restart_btn.click(
        fn=restart_application,
        inputs=[],
        outputs=[
            upload_area, interview_area, results_area, file_upload, upload_processing_message,
            extracted_skills_state, quiz_skills_state, question_list_state, question_index_state,
            interview_results_state, question_output, skill_being_quizzed_label, answer_input,
            evaluation_output, progress_label, start_validation_btn, next_question_btn,
            evaluate_btn, overall_results_display, advice_output
        ]
    )

# --- Launch the App ---
if __name__ == "__main__":
    demo.queue().launch()