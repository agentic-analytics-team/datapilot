"""
Security tests: statically scans src/ to ensure NO exec() or eval() is used anywhere.
"""
from pathlib import Path
import re


def test_no_exec_eval():
    """Verify strictly no exec( or eval( calls exist in src/."""
    src_dir = Path("agents/agent3_analytics_ml")
    assert src_dir.exists(), "src directory must exist"
    
    violations = []
    # Pattern to match exec( or eval( but not method names like evaluate(
    pattern = re.compile(r"(?<!\w)(?:exec|eval)\s*\(")
    
    for py_file in src_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for line_no, line in enumerate(content.splitlines(), start=1):
            # Ignore comments
            clean_line = line.split("#")[0].strip()
            if pattern.search(clean_line):
                violations.append(f"{py_file}:{line_no}: {line.strip()}")
                
    assert len(violations) == 0, f"Found prohibited exec() or eval() calls: {violations}"

