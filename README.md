# Agentic AI Workflow — LangGraph

A production-style multi-step agentic AI system built with LangGraph that orchestrates specialized tools through a stateful graph to perform automated healthcare and financial risk assessment. Fully open-source, no API keys required.

---

## Project Structure

```
4_langgraph_agent/
├── agent.py             # Full agentic workflow: state graph, tools, routing, LLM
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Agent Architecture

```
User Input (profile data)
        │
        ▼
┌─────────────────┐
│ extract_profile │  Parse and validate input profile
└────────┬────────┘
         │
         ▼
┌─────────────────────┐     ┌──────────────────────────┐
│  health_assessment  │     │  financial_assessment     │
│  (rule-based tool)  │     │  (rule-based tool)        │
│  → health_score     │     │  → financial_score        │
└──────────┬──────────┘     └─────────────┬────────────┘
           └──────────┬──────────────────┘
                      │
                      ▼
            ┌──────────────────┐
            │  risk_routing    │  Combine scores → low/medium/high
            └────────┬─────────┘
                     │
          ┌──────────┴──────────┐
          │ conditional routing  │
          └──────────┬──────────┘
                     │
                     ▼
           ┌──────────────────┐
           │  recommendation  │  LLM generates tailored recommendation
           └────────┬─────────┘
                    │
                    ▼
          ┌───────────────────┐
          │ report_generation │  Format final JSON risk report
          └────────┬──────────┘
                   │
                   ▼
                  END
```

---

## Features

- **Stateful graph** — LangGraph `StateGraph` with typed state schema
- **Specialized tools** — separate health and financial risk scoring functions
- **Conditional routing** — graph routes differently based on risk level
- **Audit trail** — every node appends to `tools_used` list in state
- **Local LLM** — Flan-T5 generates recommendations, no API cost
- **Structured output** — final JSON risk report per case

---

## Test Cases

Three profiles included out of the box:

| Case | Age | FICO | BP | Expected Risk |
|---|---|---|---|---|
| High-Risk Patient | 72 | 510 | 178 | HIGH |
| Low-Risk Applicant | 34 | 812 | 116 | LOW |
| Medium-Risk Case | 56 | 648 | 138 | MEDIUM |

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/yourusername/langgraph-risk-agent.git
cd langgraph-risk-agent
pip install -r requirements.txt

# 2. Run the agent
python agent.py
```

---

## Sample Output

```json
{
  "risk_assessment_report": {
    "overall_risk": "HIGH",
    "health_risk_score": 0.85,
    "financial_risk_score": 0.77,
    "recommendation": "Immediate medical intervention and financial counseling recommended...",
    "tools_executed": [
      "extract_profile",
      "health_assessment_tool",
      "financial_assessment_tool",
      "risk_router",
      "llm_recommendation",
      "report_generator"
    ],
    "profile_summary": {
      "age": 72,
      "credit_score": 510,
      "bmi": 38,
      "blood_pressure_systolic": 178
    }
  }
}
```

---

## Key Concepts Demonstrated

- **LangGraph StateGraph** — stateful multi-step agent with typed schema
- **Tool orchestration** — multiple specialized tools called in sequence
- **Conditional edges** — graph branches based on runtime state values
- **State accumulation** — `operator.add` annotation for append-only fields
- **LLM-in-the-loop** — language model as one node in a larger pipeline
- **Agentic patterns** — plan → execute → route → synthesize

---

## Tech Stack

- Python 3.10+
- LangGraph 0.1
- LangChain 0.1
- Hugging Face Transformers
- Flan-T5-base (local, open-source)
- PyTorch 2.2
