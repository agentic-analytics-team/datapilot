from dotenv import load_dotenv
from pathlib import Path

from graph import build_datapilot_graph


def run_datapilot(file_path: str, business_question: str):

    load_dotenv()

    if not file_path:
        raise ValueError("Please provide a dataset.")

    if not Path(file_path).exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if not business_question or not business_question.strip():
        raise ValueError("Please enter a business question.")

    initial_state = {
        "file_path": str(Path(file_path).resolve()),
        "business_question": business_question.strip(),
    }

    graph = build_datapilot_graph()

    print("\nStarting DataPilot workflow...")

    final_state = graph.invoke(initial_state)

    return final_state


# Optional command-line execution
def main():

    load_dotenv()

    file_path = input("Enter dataset path: ").strip()

    business_question = input(
        "Enter your business question: "
    ).strip()

    try:
        final_state = run_datapilot(
            file_path,
            business_question
        )

        print("\nWorkflow completed successfully!")

    except Exception as error:
        print(f"Execution failed: {error}")


if __name__ == "__main__":
    main()