"""Conservative schema-aware language normalization shared by planning and Q&A.

These aliases describe business concepts, never dataset-specific answers. Ambiguous
column roles return None so the caller can clarify or use its configured LLM.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import re
from typing import Any

CONCEPTS = {
    "quantity": ("units", "units ordered", "units sold", "items sold", "items ordered"),
    "revenue": ("sales", "sales revenue", "money generated", "money", "turnover"),
    "profit": ("earnings", "net income"),
    "discount": ("discounts", "price reduction", "price reductions", "discount percentage"),
    "region": ("regional",), "price": ("unit price", "pricing"),
    "churn": ("attrition", "customer loss"), "spend": ("spending",),
}
WORDS = {"average": "mean", "averages": "mean", "avg": "mean", "minimum": "min", "maximum": "max", "orders": "order", "counts": "count", "models": "model", "forecasts": "forecast", "discounts": "discount", "earnings": "profit",
         "units": "quantity", "turnover": "revenue", "western": "west", "eastern": "east",
         "northern": "north", "southern": "south", "recommend": "recommendations",
         "recommended": "recommendations", "actions": "recommendations", "association": "correlation",
         "relationship": "correlation", "associated": "correlation", "affect": "correlation"}


def words(text: str) -> str:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def canonical(text: str) -> str:
    text = words(text)
    for phrase, replacement in [("price reductions", "discount"), ("price reduction", "discount"),
                                ("units ordered", "quantity"), ("units sold", "quantity"),
                                ("items sold", "quantity"), ("units were ordered", "quantity"),
                                ("how much money", "revenue"), ("sales revenue", "revenue"),
                                ("standard deviation", "std"),
                                ("on average", "mean"), ("statistically significant", "significance")]:
        text = re.sub(rf"\b{re.escape(phrase)}\b", replacement, text)
    return " ".join(WORDS.get(w, w) for w in text.split())


def match_columns(question: str, columns: list[dict]) -> list[str]:
    q = " " + words(question) + " "
    matches: list[tuple[int, str]] = []
    for profile in columns:
        name = profile.get("name", "")
        full = words(name)
        base = " ".join(t for t in full.split() if t not in {"inr", "usd", "brl", "eur", "percent", "percentage"})
        phrases = {full, base}
        for concept, aliases in CONCEPTS.items():
            if concept in base.split():
                phrases.update(aliases)
                phrases.add(concept)
        # Single-letter columns are matched only as exact column identifiers.
        positions = [q.find(" " + p + " ") for p in phrases if p and (len(p) > 1 or p == full) and " " + p + " " in q]
        if positions:
            matches.append((min(positions), name))
    return [name for _, name in sorted(matches)]


@dataclass
class QueryIntent:
    operation: str
    columns: list[str]
    problem_type: str = "descriptive"
    target: str | None = None
    groups: list[str] = field(default_factory=list)
    parameters: dict = field(default_factory=dict)
    time_column: str | None = None


def parse_intent(question: str, columns: list[dict], numeric: list[str], temporal: list[str]) -> QueryIntent | None:
    q = words(question)
    schema_names={str(p.get("name","")).lower() for p in columns}
    identifiers=re.findall(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b",question)
    model_names={"random_forest","linear_regression","logistic_regression","gradient_boosting","seasonal_naive","holt_winters"}
    if any(name.lower() not in schema_names|model_names for name in identifiers):
        return None
    refs = match_columns(question, columns)
    if re.search(r"\b(only|specifically|xgboost|lightgbm|svm|lasso|ridge|knn|neural|hyperparameter)\b",q):
        return None
    numbers = [c for c in refs if c in numeric]
    dates = [c for c in refs if c in temporal]
    cats = [c for c in refs if c not in numeric and c not in temporal]
    if not refs:
        return None
    # Distinct fields sharing a concept require explicit column identifiers.
    for a in refs:
        for b in refs:
            if a != b and words(a) in words(b) and words(a) not in q:
                return None
    if re.search(r"\b(forecast|predict|estimate)\b", q) and re.search(r"\bquarter\b|\bq[1-4]\b", q):
        target = numbers[0] if len(numbers) == 1 else None
        time = dates[0] if len(dates) == 1 else temporal[0] if len(temporal) == 1 else None
        if target and time:
            return QueryIntent("train_forecasting_model", [time, target], "time_series_forecasting", target, time_column=time)
        return None
    if re.search(r"\b(cluster|clusters|clustering|segment|segmentation)\b", q) and len(numbers) >= 2:
        return QueryIntent("train_clustering", numbers, "clustering")
    if re.search(r"\b(predict|classify|classification|regression)\b", q):
        after = re.split(r"\b(predict|classify)\b", question, maxsplit=1, flags=re.I)
        target_refs = match_columns(re.split(r"\b(using|from|based on|with)\b", after[-1], maxsplit=1, flags=re.I)[0], columns)
        if len(target_refs) != 1:
            return None
        target = target_refs[0]
        features = [c for c in refs if c != target and c not in temporal]
        if not features:
            return None
        classification = target not in numeric or bool(re.search(r"\b(classify|classification)\b", q))
        kind = "predictive_classification" if classification else "predictive_regression"
        return QueryIntent("train_classifier" if classification else "train_regressor", [target, *features], kind, target)
    # A fast plan must not silently discard filters, calendar restrictions or
    # additional conditional requirements. The general planner handles these.
    if re.search(r"\b(where|excluding|except|only|filter|between dates)\b|\b20\d{2}\b|\bq[1-4]\b|[<>]",question,re.I):
        return None
    if re.search(r"\b(correlation|relationship|associated|association|affect|impact)\b", q) and len(numbers) == 2 and not cats:
        if sum(method in q.split() for method in ["pearson","spearman","kendall"]) > 1:
            return None
        method = "spearman" if "spearman" in q else "kendall" if "kendall" in q else "pearson"
        return QueryIntent("correlation_analysis", numbers, "diagnostic", parameters={"method": method})
    if re.search(r"\b(chi square|chi squared|independence)\b", q) and len(cats) == 2:
        return QueryIntent("chi_square_test", cats, "diagnostic")
    if len(cats) == 1 and not numbers and re.search(r"\b(distribution|frequency|counts|count)\b", q):
        return QueryIntent("distribution_analysis", cats)
    if re.search(r"\b(anova|kruskal|welch|t test|hypothesis)\b", q) and len(cats) == 1 and len(numbers) == 1:
        test = "kruskal_wallis" if "kruskal" in q else "welch" if "welch" in q or "t test" in q else "anova"
        return QueryIntent("anova_test" if test == "anova" else "hypothesis_test", [cats[0], numbers[0]], "diagnostic",
                           parameters={"group_column": cats[0], "value_column": numbers[0], "test": test})
    agg = "mean" if re.search(r"\b(mean|average|avg)\b", q) else "median" if "median" in q else "sum"
    if len(cats) == 1 and numbers and re.search(r"\b(by|across|per|each|among|compare)\b", q):
        if re.search(r"\b(mean|average|avg)\b",q) and re.search(r"\b(total|sum)\b",q):
            return None  # Multiple metric/function bindings need a full plan.
        params: dict[str, Any] = {"group_by": cats, "aggregations": {n: agg for n in numbers}}
        if re.search(r"\b(highest|largest|greatest|top|lowest|smallest)\b",q):
            if len(numbers)!=1:
                return None
            params.update(sort_by=numbers[0],ascending=bool(re.search(r"\b(lowest|smallest)\b",q)))
        return QueryIntent("group_aggregation", [cats[0], *numbers], groups=cats, parameters=params)
    if numbers and (dates or temporal) and re.search(r"\b(trend|monthly|weekly|daily|quarterly|yearly)\b", q):
        time = dates[0] if len(dates) == 1 else temporal[0] if len(temporal) == 1 else None
        granularity = next((x for x in ["monthly", "weekly", "daily", "quarterly", "yearly"] if x in q), "monthly")
        if time:
            return QueryIntent("trend_analysis", [time, *numbers], time_column=time,
                               parameters={"time_column": time, "granularity": granularity, "agg": agg})
    if numbers and not cats and re.search(r"\b(statistics|summary|describe|distribution|mean|average|median|minimum|maximum|total|sum|std)\b", q):
        stats = []
        for pattern, name in [(r"\b(mean|average|avg)\b", "mean"), (r"\bmedian\b", "median"),
                              (r"\b(minimum|min)\b", "min"), (r"\b(maximum|max)\b", "max"),
                              (r"\b(total|sum)\b", "sum"), (r"\b(std|standard deviation)\b", "std")]:
            if re.search(pattern,q):
                stats.append(name)
        return QueryIntent("descriptive_statistics", numbers, parameters={"statistics":stats} if stats else {})
    return None
