"""Evidence eligibility checks separate relevance from answer completeness."""
import re
from agents.agent5_memory_qa.query.retrieve import terms

METRICS = {"mean", "median", "total", "sum", "count", "min", "max", "std", "minimum", "maximum", "correlation", "pvalue", "mae", "rmse", "mape", "smape", "rsquared", "rocauc", "accuracy", "coefficient"}


def needs_number(query):
    return bool(terms(query) & METRICS) and not bool(terms(query) & {"recommendations", "limitations", "warnings"})


def eligible(chunk, query):
    if not needs_number(query):
        return True
    if chunk.metadata.source_type not in {"analytics", "model_metric", "future_forecast", "stat_test"}:
        return False
    if not re.search(r"[:=]\s*[-+]?\d", chunk.text):
        return False
    statistic = re.search(r"statistic:\s*([a-z0-9_%]+)", chunk.text, re.I)
    if statistic and ".records[" in str(chunk.metadata.section_path):
        requested_stat = terms(query) & {"mean", "median", "min", "max", "minimum", "maximum", "std"}
        aliases = {"minimum": "min", "maximum": "max", "median": "50%"}
        if requested_stat and statistic.group(1).lower() not in ({aliases.get(s, s) for s in requested_stat} | requested_stat):
            return False
    requested = terms(query) & {"mae", "rmse", "mape", "smape", "rsquared", "rocauc", "pvalue"}
    source = terms(chunk.text)
    if requested and not requested <= source:
        return False
    return True
