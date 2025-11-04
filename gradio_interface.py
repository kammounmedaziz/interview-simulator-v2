"""
Gradio UI for AI Technical Interviewer.
Imports all logic functions from pipeline.py
Accepts 2 JSON files: Resume JSON and Job Description JSON
"""

import gradio as gr
from pipeline import (
    NUM_QUESTIONS,
    MAX_QUIZ_SKILLS,
    skill_extraction_chain,
    question_chain,
    evaluation_chain,
    safe_invoke,
    LLMUnavailableError,
    extract_text_from_json,
    create_interview_session,
    save_session_data,
    add_question_to_session,
    update_answer_in_session,
    generate_comprehensive_analysis
)
import random
import time

# --- Gradio Interface ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 AI Technical Interviewer & Skill Validator")
    gr.Markdown("Upload your Resume (JSON) and Job Description (JSON). "
                "We will extract key skills relevant to the job and quiz you to validate your proficiency. "
                "Receive personalized feedback and guidance to enhance your skills and job readiness.")

    # State variables
    extracted_skills_state = gr.State([])
    quiz_skills_state = gr.State([])
    question_list_state = gr.State([])
    question_index_state = gr.State(0)
    interview_results_state = gr.State([])
    conversation_history_state = gr.State([])  # New state for full conversation
    session_data_state = gr.State({})  # New state for JSON session data
    session_id_state = gr.State("")  # Session ID for file naming

    # --- Upload Interface ---
    with gr.Column(visible=True) as upload_area:
        gr.Markdown("## Upload Resume & Job Description")
        with gr.Row():
            resume_upload = gr.File(label="Upload Resume (JSON)", file_types=[".json"])
            job_desc_upload = gr.File(label="Upload Job Description (JSON)", file_types=[".json"])
        start_validation_btn = gr.Button("Start Skill Validation Quiz")
        upload_processing_message = gr.Markdown(visible=False)

    # --- Interview Area ---
    with gr.Column(visible=False) as interview_area:
        gr.Markdown("## Skill Validation Quiz")
        skill_being_quizzed_label = gr.Markdown("")
        progress_label = gr.Markdown(f"### Question 1 / {NUM_QUESTIONS}")
        question_output = gr.Textbox(label="Interview Question", interactive=False, lines=3)
        answer_input = gr.Textbox(label="Your Answer", lines=5)
        with gr.Row():
            evaluate_btn = gr.Button("Evaluate My Answer")
            next_question_btn = gr.Button("Next Question")
        evaluation_output = gr.Textbox(label="Score and Feedback", interactive=False, lines=6)

    # --- Results and Advice Area ---
    with gr.Column(visible=False) as results_area:
        gr.Markdown("## Quiz Results & Personalized Advice")
        overall_results_display = gr.DataFrame(
            headers=["Question", "Skill", "Your Answer", "Score", "Proficiency"],
            datatype=["str", "str", "str", "number", "str"],
            value=[], wrap=True
        )
        advice_output = gr.Textbox(label="Your Skill Development Advice", interactive=False, lines=15)
        restart_btn = gr.Button("Start New Validation")

    # --- Define the Interface Logic ---
    def process_and_start_quiz(resume_file, job_desc_file):
        if resume_file is None or job_desc_file is None:
            yield {
                upload_processing_message: gr.update(value="<p style='color:red;'>Please upload both Resume and Job Description JSON files.</p>", visible=True),
                start_validation_btn: gr.update(interactive=True)
            }
            return

        resume_path = resume_file.name
        job_desc_path = job_desc_file.name
        
        # Extract text from JSON files
        if not resume_path.endswith(".json") or not job_desc_path.endswith(".json"):
            yield {
                upload_processing_message: gr.update(value="<p style='color:red;'>Both files must be JSON format.</p>", visible=True),
                start_validation_btn: gr.update(interactive=True)
            }
            return

        resume_text = extract_text_from_json(resume_path)
        job_description = extract_text_from_json(job_desc_path)

        if not resume_text.strip() or not job_description.strip():
            yield {
                upload_processing_message: gr.update(value="<p style='color:red;'>Could not extract text from one or both JSON files.</p>", visible=True),
                start_validation_btn: gr.update(interactive=True)
            }
            return

        yield {
            upload_processing_message: gr.update(value="<p>Analyzing resume and job description, generating quiz, please wait...</p>", visible=True),
            start_validation_btn: gr.update(interactive=False),
            resume_upload: gr.update(interactive=False),
            job_desc_upload: gr.update(interactive=False)
        }

        # Create interview session
        session_data, session_id = create_interview_session()
        session_data['candidate_info']['resume_file'] = resume_path
        session_data['candidate_info']['job_description_file'] = job_desc_path

        try:
            extracted_skills_str = safe_invoke(skill_extraction_chain, {
                "resume_text": resume_text,
                "job_description": job_description
            })
            extracted_skills = [s.strip() for s in extracted_skills_str.split(',') if s.strip()]
            extracted_skills = sorted(list(set(extracted_skills)))
            
            # Store extracted skills in session
            session_data['extracted_skills'] = extracted_skills

            if not extracted_skills or extracted_skills == ['No skills found']:
                yield {
                    upload_processing_message: gr.update(value="<p style='color:orange;'>No significant technical skills were found matching the job description. Please try other files.</p>", visible=True),
                    start_validation_btn: gr.update(interactive=True),
                    resume_upload: gr.update(interactive=True),
                    job_desc_upload: gr.update(interactive=True),
                    upload_area: gr.update(visible=True),
                    interview_area: gr.update(visible=False)
                }
                return

            quiz_skills = []
            if len(extracted_skills) > MAX_QUIZ_SKILLS:
                quiz_skills = random.sample(extracted_skills, MAX_QUIZ_SKILLS)
            else:
                quiz_skills = extracted_skills
            
            # Store quiz skills in session
            session_data['quiz_skills'] = quiz_skills

            questions = []
            question_skill_map = []
            for i in range(NUM_QUESTIONS):
                skill_for_question = quiz_skills[i % len(quiz_skills)]
                history_for_skill = [q for q, s in question_skill_map if s == skill_for_question]
                try:
                    new_question = safe_invoke(question_chain, {"skill": skill_for_question, "history": "\n".join(history_for_skill)})
                except LLMUnavailableError as le:
                    yield {
                        upload_processing_message: gr.update(value=f"<p style='color:red;'>LLM server unreachable: {le}. Please ensure the LM Studio server is running at http://localhost:1234.</p>", visible=True),
                        start_validation_btn: gr.update(interactive=True),
                        resume_upload: gr.update(interactive=True),
                        job_desc_upload: gr.update(interactive=True)
                    }
                    return

                questions.append(new_question)
                question_skill_map.append((new_question, skill_for_question))
                
                # Add question to session
                add_question_to_session(session_data, i + 1, skill_for_question, new_question)
                
                time.sleep(0.1)
            
            # Save initial session data
            save_session_data(session_data, session_id)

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
                resume_upload: gr.update(interactive=True),
                job_desc_upload: gr.update(interactive=True),
                interview_results_state: [],
                conversation_history_state: [],  # Initialize empty conversation history
                session_data_state: session_data,  # Store session data
                session_id_state: session_id  # Store session ID
            }
        except Exception as e:
            yield {
                upload_processing_message: gr.update(value=f"<p style='color:red;'>An error occurred: {e}</p>", visible=True),
                start_validation_btn: gr.update(interactive=True),
                resume_upload: gr.update(interactive=True),
                job_desc_upload: gr.update(interactive=True)
            }

    def evaluate_the_answer(question_skill_map, index, answer, current_results, conversation_history, session_data, session_id):
        current_question_text, current_skill = question_skill_map[index]

        if not answer.strip():
            evaluation = "Score: 0\nJustification: No answer was provided.\nProficiency: Beginner"
        else:
            try:
                evaluation = safe_invoke(evaluation_chain, {"question": current_question_text, "answer": answer})
                print(f"\n=== RAW EVALUATION OUTPUT ===")
                print(evaluation)
                print(f"=== END RAW OUTPUT ===\n")
            except LLMUnavailableError as le:
                evaluation = f"Score: 0\nJustification: LLM unavailable: {le}. Could not evaluate the answer.\nProficiency: Unknown"
        
        # Improved parsing logic with better error handling
        try:
            lines = evaluation.split('\n')
            score = 0
            justification = "N/A"
            proficiency = "Unknown"
            
            # Extract score
            for line in lines:
                if line.strip().startswith('Score:'):
                    score_text = line.split(':', 1)[1].strip()
                    # Extract just the number (handle cases like "Score: 8/10" or "Score: 8 out of 10")
                    import re
                    score_match = re.search(r'(\d+)', score_text)
                    if score_match:
                        score = int(score_match.group(1))
                        # Cap score at 10
                        score = min(score, 10)
                    print(f"DEBUG: Extracted score: {score} from line: {line}")
                    break
            
            # Extract justification
            for line in lines:
                if line.strip().startswith('Justification:'):
                    justification = line.split(':', 1)[1].strip()
                    print(f"DEBUG: Extracted justification: {justification[:50]}...")
                    break
            
            # Extract proficiency
            for line in lines:
                if line.strip().startswith('Proficiency:'):
                    proficiency = line.split(':', 1)[1].strip()
                    print(f"DEBUG: Extracted proficiency: {proficiency}")
                    break
            
            # Validate we got a valid score
            if score == 0 and answer.strip():
                print(f"WARNING: Got score of 0 for a non-empty answer. Check evaluation format.")
                print(f"Full evaluation text:\n{evaluation}")
                
        except Exception as e:
            print(f"ERROR in parsing evaluation: {e}")
            print(f"Full evaluation text:\n{evaluation}")
            score = 0
            justification = f"Could not parse evaluation: {str(e)}"
            proficiency = "Unknown"

        print(f"FINAL PARSED: Score={score}, Proficiency={proficiency}")

        current_results.append({
            'Question': current_question_text,
            'Skill': current_skill,
            'Candidate_Answer': answer if answer.strip() else "No answer provided.",
            'Score': score,
            'Justification': justification,
            'Proficiency': proficiency
        })
        
        # Add to conversation history
        conversation_entry = f"Question {index + 1} (Skill: {current_skill}):\n{current_question_text}\n\nCandidate's Answer:\n{answer if answer.strip() else 'No answer provided.'}\n\nEvaluation:\n{evaluation}\n"
        conversation_history.append(conversation_entry)
        
        # Update session data with answer and evaluation
        update_answer_in_session(session_data, index + 1, 
                                 answer if answer.strip() else "No answer provided.",
                                 evaluation, score, proficiency, justification)
        
        # Save updated session data
        save_session_data(session_data, session_id)
        
        return {
            evaluation_output: gr.update(value=evaluation),
            interview_results_state: current_results,
            conversation_history_state: conversation_history,
            session_data_state: session_data,
            evaluate_btn: gr.update(interactive=False),
            next_question_btn: gr.update(interactive=True)
        }
        
        return {
            evaluation_output: gr.update(value=evaluation),
            interview_results_state: current_results,
            conversation_history_state: conversation_history,
            session_data_state: session_data,
            evaluate_btn: gr.update(interactive=False),
            next_question_btn: gr.update(interactive=True)
        }

    def show_next_question(question_skill_map, index, current_results, conversation_history, session_data, session_id):
        new_index = index + 1
        
        if new_index >= len(question_skill_map):
            # Generate comprehensive final analysis using session data
            try:
                advice = generate_comprehensive_analysis(session_data)
                
                # Save final analysis to session
                session_data['final_analysis'] = advice
                save_session_data(session_data, session_id)
                
            except LLMUnavailableError as le:
                advice = f"LLM unavailable: {le}. Could not generate personalized advice."
            except Exception as e:
                advice = f"Error generating analysis: {e}"

            df_data = []
            for q_num, res in enumerate(current_results):
                question_text, skill_text = question_skill_map[q_num]
                df_data.append([
                    question_text,
                    skill_text,
                    res['Candidate_Answer'],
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
            evaluate_btn: gr.update(interactive=True),
            next_question_btn: gr.update(interactive=False)
        }

    def restart_application():
        return {
            upload_area: gr.update(visible=True),
            interview_area: gr.update(visible=False),
            results_area: gr.update(visible=False),
            resume_upload: None,
            job_desc_upload: None,
            upload_processing_message: gr.update(visible=False),
            extracted_skills_state: [],
            quiz_skills_state: [],
            question_list_state: [],
            question_index_state: 0,
            interview_results_state: [],
            conversation_history_state: [],  # Reset conversation history
            session_data_state: {},  # Reset session data
            session_id_state: "",  # Reset session ID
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
        inputs=[resume_upload, job_desc_upload],
        outputs=[
            upload_processing_message, start_validation_btn, resume_upload, job_desc_upload,
            extracted_skills_state, quiz_skills_state, question_list_state, question_index_state,
            question_output, skill_being_quizzed_label, answer_input, evaluation_output, progress_label,
            upload_area, interview_area, next_question_btn, evaluate_btn, interview_results_state,
            conversation_history_state, session_data_state, session_id_state
        ]
    )

    evaluate_btn.click(
        fn=evaluate_the_answer,
        inputs=[question_list_state, question_index_state, answer_input, interview_results_state, 
                conversation_history_state, session_data_state, session_id_state],
        outputs=[evaluation_output, interview_results_state, conversation_history_state, 
                session_data_state, evaluate_btn, next_question_btn]
    )

    next_question_btn.click(
        fn=show_next_question,
        inputs=[question_list_state, question_index_state, interview_results_state, 
                conversation_history_state, session_data_state, session_id_state],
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
            upload_area, interview_area, results_area, resume_upload, job_desc_upload, upload_processing_message,
            extracted_skills_state, quiz_skills_state, question_list_state, question_index_state,
            interview_results_state, conversation_history_state, session_data_state, session_id_state,
            question_output, skill_being_quizzed_label, answer_input,
            evaluation_output, progress_label, start_validation_btn, next_question_btn,
            evaluate_btn, overall_results_display, advice_output
        ]
    )

# --- Launch the App ---
if __name__ == "__main__":
    demo.queue().launch()
