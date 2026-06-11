"""
Agentic AI Workflow — LangGraph
Task: Automated Healthcare & Financial Risk Assessment Agent
- Orchestrates multiple specialized tools via a stateful graph
- Routes decisions based on patient/applicant profile
- Fully local, open-source (Flan-T5 + rule-based tools)
"""

from langgraph.graph import StateGraph, END
from langchain_community.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from typing import TypedDict, Annotated
import operator
import torch
import json

LLM_MODEL = "google/flan-t5-base"


# ── State Schema ─────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    input: str                          # raw user query
    profile: dict                       # extracted profile data
    health_risk_score: float            # output of health_risk_tool
    financial_risk_score: float         # output of financial_risk_tool
    combined_risk: str                  # low / medium / high
    recommendation: str                 # final recommendation text
    tools_used: Annotated[list, operator.add]  # audit trail
    final_output: str                   # formatted final report


# ── Local LLM ────────────────────────────────────────────────────────────────
def build_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=200,
        temperature=0.1,
        device=0 if torch.cuda.is_available() else -1
    )
    return HuggingFacePipeline(pipeline=pipe)


# ── Tool Functions ────────────────────────────────────────────────────────────
def health_risk_tool(profile: dict) -> float:
    """
    Rule-based health risk scoring tool.
    Returns a score 0.0 (low) to 1.0 (high).
    """
    score = 0.0
    age = profile.get("age", 0)
    bp = profile.get("blood_pressure_systolic", 120)
    glucose = profile.get("glucose", 90)
    bmi = profile.get("bmi", 22)
    cholesterol = profile.get("cholesterol", 180)
    smoker = profile.get("smoker", False)

    if age > 65:       score += 0.20
    elif age > 50:     score += 0.10

    if bp > 160:       score += 0.20
    elif bp > 140:     score += 0.12
    elif bp > 130:     score += 0.06

    if glucose > 180:  score += 0.20
    elif glucose > 126: score += 0.12
    elif glucose > 100: score += 0.05

    if bmi > 35:       score += 0.15
    elif bmi > 30:     score += 0.08
    elif bmi > 27:     score += 0.03

    if cholesterol > 280: score += 0.15
    elif cholesterol > 240: score += 0.08

    if smoker:         score += 0.15

    return round(min(score, 1.0), 3)


def financial_risk_tool(profile: dict) -> float:
    """
    Rule-based financial risk scoring tool.
    Returns a score 0.0 (low) to 1.0 (high).
    """
    score = 0.0
    fico = profile.get("credit_score", 700)
    dti = profile.get("debt_to_income", 0.3)
    missed_payments = profile.get("missed_payments_12mo", 0)
    bankruptcies = profile.get("bankruptcies", 0)
    employment_years = profile.get("employment_years", 3)

    if fico < 500:     score += 0.30
    elif fico < 580:   score += 0.22
    elif fico < 640:   score += 0.14
    elif fico < 700:   score += 0.07

    if dti > 0.65:     score += 0.25
    elif dti > 0.50:   score += 0.16
    elif dti > 0.40:   score += 0.08

    score += min(missed_payments * 0.08, 0.24)
    score += min(bankruptcies * 0.20, 0.20)

    if employment_years < 1:   score += 0.12
    elif employment_years < 2: score += 0.06

    return round(min(score, 1.0), 3)


def combine_risk_scores(health_score: float, financial_score: float) -> str:
    """Combine health and financial risk into final category."""
    combined = (health_score * 0.5) + (financial_score * 0.5)
    if combined >= 0.55:   return "high"
    elif combined >= 0.30: return "medium"
    else:                  return "low"


# ── Graph Nodes ───────────────────────────────────────────────────────────────
def extract_profile_node(state: AgentState) -> AgentState:
    """Parse structured profile from state input."""
    profile = state.get("profile", {})
    print(f"  [extract_profile] Profile keys: {list(profile.keys())}")
    return {**state, "tools_used": ["extract_profile"]}


def health_assessment_node(state: AgentState) -> AgentState:
    """Run health risk tool."""
    score = health_risk_tool(state["profile"])
    print(f"  [health_assessment] Score: {score}")
    return {**state, "health_risk_score": score, "tools_used": ["health_assessment_tool"]}


def financial_assessment_node(state: AgentState) -> AgentState:
    """Run financial risk tool."""
    score = financial_risk_tool(state["profile"])
    print(f"  [financial_assessment] Score: {score}")
    return {**state, "financial_risk_score": score, "tools_used": ["financial_assessment_tool"]}


def risk_routing_node(state: AgentState) -> AgentState:
    """Combine scores and determine overall risk level."""
    combined = combine_risk_scores(
        state["health_risk_score"],
        state["financial_risk_score"]
    )
    print(f"  [risk_routing] Combined risk: {combined}")
    return {**state, "combined_risk": combined, "tools_used": ["risk_router"]}


def recommendation_node(state: AgentState, llm) -> AgentState:
    """Generate recommendation using LLM based on risk level."""
    profile = state["profile"]
    risk = state["combined_risk"]
    h_score = state["health_risk_score"]
    f_score = state["financial_risk_score"]

    prompt = f"""Given the following risk assessment, provide a brief recommendation:
Health Risk Score: {h_score} (0=low, 1=high)
Financial Risk Score: {f_score} (0=low, 1=high)
Overall Risk Level: {risk}
Patient Age: {profile.get('age', 'unknown')}
Credit Score: {profile.get('credit_score', 'unknown')}

Provide a 2-sentence recommendation for this {risk} risk case."""

    recommendation = llm.invoke(prompt)
    print(f"  [recommendation] Generated for {risk} risk profile")
    return {**state, "recommendation": recommendation, "tools_used": ["llm_recommendation"]}


def report_generation_node(state: AgentState) -> AgentState:
    """Format final output report."""
    report = {
        "risk_assessment_report": {
            "overall_risk": state["combined_risk"].upper(),
            "health_risk_score": state["health_risk_score"],
            "financial_risk_score": state["financial_risk_score"],
            "recommendation": state["recommendation"],
            "tools_executed": state["tools_used"],
            "profile_summary": {
                k: v for k, v in state["profile"].items()
                if k in ["age", "credit_score", "bmi", "blood_pressure_systolic"]
            }
        }
    }
    final_output = json.dumps(report, indent=2)
    print(f"  [report_generation] Report generated")
    return {**state, "final_output": final_output, "tools_used": ["report_generator"]}


# ── Conditional Routing ───────────────────────────────────────────────────────
def route_after_risk(state: AgentState) -> str:
    """Route based on combined risk — could trigger different downstream paths."""
    risk = state.get("combined_risk", "medium")
    if risk == "high":
        return "high_risk_path"
    else:
        return "standard_path"


# ── Build Graph ───────────────────────────────────────────────────────────────
def build_agent(llm):
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("extract_profile",      extract_profile_node)
    graph.add_node("health_assessment",    health_assessment_node)
    graph.add_node("financial_assessment", financial_assessment_node)
    graph.add_node("risk_routing",         risk_routing_node)
    graph.add_node("recommendation",       lambda s: recommendation_node(s, llm))
    graph.add_node("report_generation",    report_generation_node)

    # Define edges
    graph.set_entry_point("extract_profile")
    graph.add_edge("extract_profile",      "health_assessment")
    graph.add_edge("health_assessment",    "financial_assessment")
    graph.add_edge("financial_assessment", "risk_routing")

    # Conditional routing after risk assessment
    graph.add_conditional_edges(
        "risk_routing",
        route_after_risk,
        {
            "high_risk_path": "recommendation",   # LLM generates detailed recommendation
            "standard_path":  "recommendation",   # same node, different data
        }
    )
    graph.add_edge("recommendation",  "report_generation")
    graph.add_edge("report_generation", END)

    return graph.compile()


# ── Test Cases ────────────────────────────────────────────────────────────────
TEST_CASES = [
    {
        "name": "High-Risk Patient",
        "profile": {
            "age": 72,
            "blood_pressure_systolic": 178,
            "glucose": 210,
            "bmi": 38,
            "cholesterol": 285,
            "smoker": True,
            "credit_score": 510,
            "debt_to_income": 0.68,
            "missed_payments_12mo": 3,
            "bankruptcies": 1,
            "employment_years": 0.5
        }
    },
    {
        "name": "Low-Risk Applicant",
        "profile": {
            "age": 34,
            "blood_pressure_systolic": 116,
            "glucose": 88,
            "bmi": 22,
            "cholesterol": 172,
            "smoker": False,
            "credit_score": 812,
            "debt_to_income": 0.18,
            "missed_payments_12mo": 0,
            "bankruptcies": 0,
            "employment_years": 8
        }
    },
    {
        "name": "Medium-Risk Case",
        "profile": {
            "age": 56,
            "blood_pressure_systolic": 138,
            "glucose": 112,
            "bmi": 29,
            "cholesterol": 238,
            "smoker": False,
            "credit_score": 648,
            "debt_to_income": 0.41,
            "missed_payments_12mo": 1,
            "bankruptcies": 0,
            "employment_years": 4
        }
    }
]


def main():
    print("Loading LLM...")
    llm = build_llm()

    print("Building agent graph...")
    agent = build_agent(llm)

    for case in TEST_CASES:
        print(f"\n{'='*60}")
        print(f"Processing: {case['name']}")
        print("="*60)

        initial_state = AgentState(
            input=f"Assess risk for: {case['name']}",
            profile=case["profile"],
            health_risk_score=0.0,
            financial_risk_score=0.0,
            combined_risk="",
            recommendation="",
            tools_used=[],
            final_output=""
        )

        result = agent.invoke(initial_state)

        print(f"\nFINAL REPORT:")
        print(result["final_output"])
        print(f"\nTools executed: {result['tools_used']}")


if __name__ == "__main__":
    main()
