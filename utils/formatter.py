def print_agent1_report(state: dict):

    profile = state["dataset_profile"]
    summary = profile["summary"]
    columns = profile["columns"]
    quality = state["quality_report"]
    understanding = state["question_analysis"]

    print("\n" + "=" * 65)
    print("                 DATAPILOT - AGENT 1 REPORT")
    print("=" * 65)

    # Dataset Summary
    print("\n[1] DATASET OVERVIEW")
    print("-" * 65)
    print(f"  Total Rows       : {summary['rows']}")
    print(f"  Total Columns    : {summary['columns']}")
    print(f"  Numeric Columns  : {', '.join(summary['numeric_columns'])}")
    print(f"  Categorical      : {', '.join(summary['categorical_columns'])}")
    print(f"  Date Columns     : {', '.join(summary['datetime_columns'])}")

    # Column Profiles
    print("\n[2] COLUMN PROFILING")
    print("-" * 65)

    print(
        f"{'Column':<15}{'Data Type':<12}"
        f"{'Missing':<12}{'Unique':<10}"
    )
    print("-" * 65)

    for col in columns:
        print(
            f"{col['name']:<15}"
            f"{col['data_type']:<12}"
            f"{col['missing_count']:<12}"
            f"{col['unique_count']:<10}"
        )

    # Data Quality
    print("\n[3] DATA QUALITY REPORT")
    print("-" * 65)

    if quality:
        for index, issue in enumerate(quality, start=1):
            print(f"\n  Issue {index}")
            print(f"  Column       : {issue['column']}")
            print(f"  Type         : {issue['issue_type']}")
            print(f"  Description  : {issue['description']}")
            print(f"  Severity     : {issue['severity'].upper()}")
    else:
        print("  No data quality issues detected.")

    # Business Understanding
    print("\n[4] BUSINESS UNDERSTANDING")
    print("-" * 65)

    print(f"  Objective    : {understanding['business_objective']}")
    print(f"  Target       : {understanding['target_variable']}")
    print(f"  Problem Type : {understanding['problem_type']}")

    print("\n  Relevant Features:")
    for feature in understanding["relevant_features"]:
        print(f"    - {feature}")

    print("\n  Analysis Focus:")
    for focus in understanding["analysis_focus"]:
        print(f"    - {focus}")

    print("\n  Assumptions:")
    for assumption in understanding["assumptions"]:
        print(f"    - {assumption}")

    print("\n  Ambiguities:")
    for ambiguity in understanding["ambiguities"]:
        print(f"    - {ambiguity}")

    print("\n" + "=" * 65)
    print("             AGENT 1 COMPLETED SUCCESSFULLY")
    print("=" * 65)