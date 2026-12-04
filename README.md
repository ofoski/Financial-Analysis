# LLM Financial Analysis

![LLM: Gemma 4 31B](https://img.shields.io/badge/LLM-Gemma%204%2031B-blueviolet)
![LangGraph](https://img.shields.io/badge/LangGraph-pipeline-blueviolet)
![Fine-tuning: QLoRA](https://img.shields.io/badge/fine--tuning-QLoRA-blueviolet)
![MCP](https://img.shields.io/badge/MCP-000000?logo=modelcontextprotocol&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![CI: lint](https://img.shields.io/github/actions/workflow/status/ofoski/Financial-Analysis/lint.yml?label=CI%3A%20lint)
![CI: test](https://img.shields.io/github/actions/workflow/status/ofoski/Financial-Analysis/test.yml?label=CI%3A%20test)

Ask questions about US public companies in plain English, such as *"What was Microsoft's free cash flow from 2022 to 2024?"*, and get answers built from the companies' real SEC 10-K and 10-Q filings, with every value traced back to its report.

<img width="2618" height="1434" alt="image" src="https://github.com/user-attachments/assets/651cb3bb-fe6c-4277-ad37-bb5ef109d3d9" />


## 🧩 The project in three parts

| Part | What it is |
|---|---|
| **Financial Assistant** (`financial_assistant/`, version 2) | A chat app. An LLM pipeline reads the question, finds the company and its filing, picks the right line items, calculates metrics and writes the answer. Runs Gemma 4 31B through Hugging Face, with monitoring and a monthly cost stop. [Live demo](https://ofoski-financial-assistant.hf.space). |
| **Variable Lookup** (`variable_lookup/`, version 1) | The first version: pick a company, period and variables from dropdowns; a fine-tuned Qwen2.5-3B (QLoRA, 4-bit) picks the line items. [Live demo](https://huggingface.co/spaces/Ofoski/filing-variable-lookup). |
| **MCP server** (`services/mcp_server/`) | Five tools (`search_company`, `find_report`, `get_report`, `get_shares_outstanding`, `get_prices`) that let an AI agent such as Claude find a company, read its SEC filings, shares and split-adjusted stock prices, and do the analysis itself. A judge agent (`.claude/agents/financial-evaluator.md`) can check the answer like a senior financial analyst. |

## ⚙️ How the Financial Assistant works

A LangGraph workflow of seven steps, with conversation memory, checked by an LLM judge, and a fallback agent for the questions the workflow can't answer well:

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'lineColor': '#57606a', 'primaryTextColor': '#1f2328', 'fontSize': '14px'}, 'flowchart': {'curve': 'basis', 'nodeSpacing': 45, 'rankSpacing': 70, 'padding': 12}}}%%
flowchart LR
    Q([Question]) --> W[Workflow]
    W --> J{Judge}
    J --> OK([Answer shown])
    J --> AG[Agent]
    AG --> J2{Judge}
    J2 --> OK
    J2 --> AG
    J2 --> NV([Shown as not fully verified])

    classDef judge fill:#fff3cd,stroke:#d4a017
    classDef agent fill:#e3f2fd,stroke:#1e88e5
    classDef work fill:#f6f8fa,stroke:#8c959f
    class J,J2 judge
    class AG agent
    class W work
    linkStyle 2,5 stroke:#2da44e,stroke-width:2px
    linkStyle 3,6,7 stroke:#cf222e,stroke-width:2px
```

🟩 pass · 🟥 fail (the agent gets one retry)

**The workflow:**

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'lineColor': '#57606a', 'primaryTextColor': '#1f2328', 'fontSize': '14px'}, 'flowchart': {'curve': 'basis', 'nodeSpacing': 45, 'rankSpacing': 70, 'padding': 12}}}%%
flowchart LR
    R[Rewrite] --> X[Extract] --> RS[Resolve] --> F[Format layer] --> V[Values] --> C[Calculate] --> AN[Answer]
    R -.->|just a reply| E1([Reply])
    X -.->|information missing| A1([Ask the user])

    classDef work fill:#f6f8fa,stroke:#8c959f
    class R,X,RS,F,V,C,AN work
```

1. **Rewrite:** reads the conversation and turns a follow-up ("and in 2023?") into a complete question; a message that needs no lookup ends here.
2. **Extract:** finds the companies, periods, variables and metrics asked for; if something is missing, the answer asks for it.
3. **Resolve:** finds each company on SEC and the filing for each period.
4. **Format layer:** skips variables a company's type doesn't report (for example, gross profit for a bank).
5. **Values:** reads the statement from the filing and has the model pick the line item(s) for each variable.
6. **Calculate:** computes metrics such as margins, ratios and growth.
7. **Answer:** writes the answer, with a details table of values and sources, and a chart when it helps.
8. **Judge:** a separate LLM checks the answer before it's shown: the line items and their tags, the formula and the answer, using its own finance knowledge (not the arithmetic).
9. **Agent:** when the judge fails the answer, an agent answers instead, with tools to read any statement line of any year, the shares outstanding, the split-adjusted share price and a calculator. Its answer is judged too, with one retry; if it still fails, the answer says it couldn't be fully verified. This covers valuation (P/E, P/B, EV/EBITDA, dividend yield and more) and ratio analysis (ROE, ROIC, cash conversion cycle and more).

Simple questions stay on the fast pipeline (a few seconds, under $0.001); only the ones it gets wrong or can't do go to the agent.

## 📊 Results

Both versions were tested on the same held-out set of 1,440 examples from 48 companies (2 per sector, 24 sectors):

| Version | Model | Exact match |
|---|---|---|
| Financial Assistant (v2) | Gemma 4 31B with company structure, FASB definitions and a format layer | **97.99%** |
| Variable Lookup (v1) | Fine-tuned Qwen2.5-3B (QLoRA) | 92.4% |

Counting the same value reached through other line items as correct, version 2 reaches about 98.8%.

## 📈 Monitoring and cost

Every question is saved anonymously (tokens, time, cost and memory, per question and per step) to a private store, with the path it took (pipeline or agent), how often the judge failed it, the agent's tries, and whether the answer shown was verified. Visitors see their own usage in a **Usage** tab. A private admin page shows the remaining Hugging Face credit, tokens, average time and unanswered questions, and each question's steps: the judge's reasons and the agent's tool calls. The app stops answering before the monthly credit runs out, so it can never be billed beyond it.

## 💻 Running it yourself

Python 3.10 or newer. Settings are read from environment variables, never written in the code.

**Financial Assistant**
```bash
pip install -r financial_assistant/requirements.txt
python financial_assistant/app.py        # the chat app
python financial_assistant/admin.py      # the private admin page (optional)
```
| Setting | What it is |
|---|---|
| `HF_TOKEN` | Hugging Face token with "Make calls to Inference Providers" (and "Read billing usage" for the credit check) |
| `SEC_USER_AGENT` | your name and email; SEC asks every program to identify itself |
| `MONITORING_BUCKET` | optional: a private Hugging Face bucket to keep the monitoring history |

**Variable Lookup** needs an NVIDIA GPU with CUDA:
```bash
pip install -r variable_lookup/requirements.txt gradio
cd variable_lookup
python app.py
```

**MCP server**, with Python or Docker:
```bash
pip install -r services/mcp_server/requirements.txt
python services/mcp_server/server.py
```
Set `SEC_USER_AGENT` (your name and email) first, as SEC asks. The server runs at `http://localhost:8000`; then open Claude Code in this folder (`.mcp.json` points to the server) and ask a question.

## ⚠️ Limitations

- **US filers only:** only 10-K and 10-Q reports are read, so companies that file 20-F or 40-F (mostly outside the US) aren't supported.
- **Recent reports only:** the numbers are read from labels inside each report (Inline XBRL), which the SEC required from 2019 to 2021 depending on company size, so older reports can't be read.
- **The company's own mistakes:** a report tagged with the wrong fiscal year, for example, can make that period unavailable.
- **Composite scores:** scores built from many lines and rules, such as the Altman Z-score or Piotroski F-score, are often not answered reliably; they're usually marked as not fully verified.

## 📁 Project structure

```
financial_assistant/     Version 2: the chat app, its pipeline, monitoring and admin page
variable_lookup/         Version 1: the dropdown app with the fine-tuned model
qlora_adapter/           The fine-tuned Qwen2.5-3B adapter used by version 1
services/mcp_server/     The MCP server for AI agents
xbrl_pipeline/           Shared code that finds SEC filings and reads their XBRL data
```
