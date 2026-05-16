# backend/app.py
from typing import TypedDict
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END

app = FastAPI(title="AI Interviewer Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Connects instantly to your local llama3.1:8b ---
try:
    local_llm = ChatOllama(model="llama3.1:8b", temperature=0.3)
except Exception as e:
    print(f"Ollama Connection Error: {e}")
    local_llm = None

# --- LangGraph State ---
class InterviewState(TypedDict):
    messages: list
    ocr_context: str
    student_response: str
    question_count: int
    evaluation_report: str

# --- Agent Nodes ---
def interviewer_agent(state: InterviewState):
    from langchain_core.messages import SystemMessage
    ocr_data = state.get("ocr_context", "No screen data visible.")
    
    sys_prompt = SystemMessage(content=(
        f"You are a strict technical panel interviewer. Screen Data: {ocr_data}\n"
        f"Ask one short, challenging technical follow-up question based on the context and conversation history. Max 2 sentences."
    ))
    
    messages_for_llm = [sys_prompt] + state["messages"]
    
    response = local_llm.invoke(messages_for_llm) if local_llm else "Explain your core architecture."
    # Handle both object or raw string extraction patterns smoothly
    content = response.content if hasattr(response, 'content') else str(response)
    
    return {
        "messages": state["messages"] + [AIMessage(content=content)],
        "question_count": state["question_count"] + 1
    }

def evaluator_agent(state: InterviewState):
    history = "\n".join([f"{msg.type}: {msg.content}" for msg in state["messages"]])
    
    prompt = (
        f"Generate a final grade card based on this interview performance:\n{history}\n\n"
        f"Provide a crisp breakdown out of 25 for: Technical Depth, Clarity, Originality, Implementation."
    )
    
    report = local_llm.invoke(prompt) if local_llm else "Evaluation Compile Failure."
    content = report.content if hasattr(report, 'content') else str(report)
    return {"evaluation_report": content}

# --- Build Graph ---
workflow = StateGraph(InterviewState)
workflow.add_node("interviewer", interviewer_agent)
workflow.add_node("evaluator", evaluator_agent)
workflow.add_edge(START, "interviewer")
workflow.add_edge("interviewer", END)
graph_engine = workflow.compile()

# --- API Endpoints ---
class InterviewRequest(BaseModel):
    messages: list = []
    ocr_context: str
    student_response: str
    question_count: int

@app.post("/api/interview/next")
async def process_next_turn(payload: InterviewRequest):
    history = [AIMessage(content=msg.get("content")) if msg.get("role") == "assistant" else HumanMessage(content=msg.get("content")) for msg in payload.messages]

    initial_state = {
        "messages": history,
        "ocr_context": payload.ocr_context,
        "student_response": payload.student_response,
        "question_count": payload.question_count,
        "evaluation_report": ""
    }
    
    updated_state = graph_engine.invoke(initial_state)
    return {
        "ai_question": updated_state["messages"][-1].content,
        "question_count": updated_state["question_count"]
    }

@app.post("/api/interview/evaluate")
async def generate_final_report(payload: InterviewRequest):
    history = [HumanMessage(content=msg.get("content")) if msg.get("role")=="user" else AIMessage(content=msg.get("content")) for msg in payload.messages]
    
    eval_state = {
        "messages": history,
        "ocr_context": payload.ocr_context,
        "student_response": payload.student_response,
        "question_count": payload.question_count,
        "evaluation_report": ""
    }
    
    result_state = evaluator_agent(eval_state)
    return {"report": result_state["evaluation_report"]}