# DataPilot

The report-based improvements and current target checks are documented in
[Report alignment and verification](docs/REPORT_ALIGNMENT.md). The new 50-case
functional benchmark passes all nine target gates on its explicitly defined
cases; it is not an independent reproduction of the paper's unavailable gold set.
Earlier presentation measurements remain preserved under `docs/presentation/`.

The workflow is **Agent 1 (business/data understanding) → Agent 2 (analysis planning) → Agent 3 (analytics and ML) → Agent 4 (reports and insights) → Agent 5 (memory and Q&A)**. Agent 3's results appear in frontend section 5; Agent 4's report appears in section 6; Agent 5's cited follow-up chat appears in section 7.

Agent 5 follows the existing folder conventions: runtime in `agents/agent5_memory_qa/`,
schemas in `models/agent5_models.py`, state/config in `core/agent5_*.py`, and UI in
`frontend/agent5_results.py`. It stores evidence and conversation turns locally in
the Git-ignored `data/memory/memory.sqlite3`. Follow-up questions use a private
LangGraph and do not rerun Agents 1–4 or need another API key. See the
[folder map, code review and usage](docs/agent5/INTEGRATION.md).

From the project root in PowerShell:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

Agents 1 and 2 use `GROQ_API_KEY` and `GROQ_MODEL` from the root `.env`. Agent 3 executes locally and uses a deterministic summary by default. Optional `AGENT3_USE_LLM=true` enables narration through the same Groq configuration.

Explicit requests use schema-resolved understanding and plans in the default
`DATAPILOT_PLANNING_MODE=auto` mode. Complex questions use the shared Groq model;
set `DATAPILOT_PLANNING_MODE=llm` to force that path. Unknown essential fields
request clarification before analytics.

Agent 4 defaults to `AGENT4_USE_LLM=auto`: schema-resolved plans use a local
computed report, while other plans use Groq. Set `true` to force Groq or `false`
to force a local report. AI failures retain the labeled computed-evidence fallback.
Partial analyses produce partial reports with limitations.

Agent 4 follows the same folder conventions:

| Folder/file | Responsibility |
|---|---|
| `agents/agent4_report_insight/agent4.py` | Report generation and LangGraph node |
| `agents/agent4_report_insight/evidence.py` | Native Agent 3 input adapter and numeric/evidence checks |
| `agents/agent4_report_insight/reporting.py` | Markdown rendering and local summary |
| `models/agent4_models.py` | Validated findings, insights, recommendations and report |
| `core/state.py` | Shared `report_results` and Markdown `report` fields |
| `core/llm_config.py` | Existing shared Groq configuration |
| `frontend/agent4_results.py` | Frontend section 6 and Markdown/JSON downloads |
| `tests/test_agent4.py` | Agent, graph, failure handling and frontend checks |
| `scripts/run_agent4.py` | Generate a report from saved Agent 3 results |
| `outputs/<run_id>/agent4_report.json`, `report.md` | Persisted report artifacts |

The teammate's unused alternate state/LLM configuration and duplicate Agent 3 schema are archived under `artifacts/agent4_legacy/`. The original source is backed up in `backups/before_agent4_integration.zip`. See [Agent 4 integration and review notes](docs/agent4/INTEGRATION.md).

To report on an existing analysis without LLM calls, replace `<run_id>` with its actual output folder:

```powershell
.venv\Scripts\python.exe scripts/run_agent4.py --results "outputs/<run_id>/results.json" --offline
```

For the integrated Agent 3/4/5 checks:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_agent5.py tests/test_forecasting_workflow.py tests/test_agent4.py tests/test_agent3.py tests/agent3 -q
```

Agent 3 code belongs in these locations:

| Folder/file | Responsibility |
|---|---|
| `agents/agent3_analytics_ml/agent.py` | DataPilot node and upstream-state adapter |
| `agents/agent3_analytics_ml/graph.py` | Private analytics LangGraph workflow |
| `agents/agent3_analytics_ml/nodes/` | Execution stages |
| `agents/agent3_analytics_ml/tools/` | Data transforms, statistics, modeling, charts |
| `agents/agent3_analytics_ml/registry/` | Algorithms and evaluation metrics |
| `agents/agent3_analytics_ml/capabilities.py` | Executable operations and planner parameter contracts |
| `models/agent3_models.py` | Input/output validation and serialization |
| `core/agent3_state.py` | Private subgraph state |
| `core/agent3_config.py` | Output location and execution settings |
| `frontend/agent3_results.py` | Results, charts, warnings, downloads |
| `tests/test_agent3.py`, `tests/agent3/` | Integration and teammate regression tests |
| `tests/fixtures/agent3/` | Example datasets and plans |
| `scripts/` | Standalone runner and fixture generator |
| `outputs/<run_id>/` | New results, predictions, model artifacts, figures |

See [the integration notes](docs/agent3/INTEGRATION.md) for the code review, detailed migration map, operation constraints, and verification results.

Run Agent 3 with the included native DataPilot example, without LLM calls:

```powershell
.venv\Scripts\python.exe scripts/run_agent3.py --dataset tests/fixtures/agent3/datapilot_demo.csv --plan-json tests/fixtures/agent3/datapilot_demo_plan.json
```

The example computes East revenue **450** and West revenue **510**, saves their chart, and calculates the spend/revenue correlation. Its input is synthetic test data.

Agent 3 checks:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest tests/test_agent3.py tests/agent3 -q
```

The Agent 2 suite now uses the current native schemas and workflow contracts;
the complete regression suite can be run with `python -m pytest tests -q`.

Explicit calendar-quarter sales requests now produce dated future forecasts, monthly totals,
and a forecast CSV, separately from historical holdout predictions. Agent 2 uses JSON mode
and can build a validated calendar forecast plan if its model replies remain invalid.
See [forecasting behavior and verification](docs/FORECASTING.md) for assumptions and limits.
