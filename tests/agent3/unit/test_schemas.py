"""
Unit tests for Pydantic schemas, validation, and serialization.
"""
import json
from pathlib import Path
import pytest
from models.agent3_models import (
    Agent1Output,
    Agent2Output,
    AnalyticsResults,
    InputContractError,
    convert_numpy_types
)
import numpy as np


def test_schema_validates_positive_fixtures():
    """All 4 positive state fixtures must validate cleanly."""
    states_dir = Path("tests/fixtures/agent3/states")
    for f in ["churn.json", "sales.json", "segments.json", "demand.json"]:
        p = states_dir / f
        assert p.exists()
        data = json.loads(p.read_text(encoding="utf-8"))
        a1 = Agent1Output.model_validate(data["agent1_output"])
        a2 = Agent2Output.model_validate(data["agent2_output"])
        assert a1.business_question is not None
        assert len(a2.analysis_plan) > 0


def test_convert_numpy_types():
    """Test NumPy type sanitization."""
    d = {
        "int": np.int64(42),
        "float": np.float64(3.1415),
        "bool": np.bool_(True),
        "arr": np.array([1, 2, 3]),
        "nan": float("nan")
    }
    cleaned = convert_numpy_types(d)
    assert type(cleaned["int"]) is int
    assert type(cleaned["float"]) is float
    assert type(cleaned["bool"]) is bool
    assert type(cleaned["arr"]) is list
    assert cleaned["nan"] is None
    # Must be JSON serializable
    dumped = json.dumps(cleaned)
    assert "42" in dumped

