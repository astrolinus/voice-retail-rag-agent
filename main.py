from google.genai.errors import ServerError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai.chat_models import GoogleAPIError

from assistant import ask_assistant_stream, build_assistant_chain
from erp import STORES, ensure_erp_db
from rag import load_config
from vector import retriever
from voice import CLEAR_COMMANDS, QUIT_COMMANDS, normalize_command


def print_commands() -> None:
    """Display supported text CLI commands."""
    print(
        "Commands:\n"
        "  - Type any product query or ProductID to ask the assistant\n"
        "  - Type 'clear' / 'clear history' to reset conversation context\n"
        "  - Type 'help' to show this list\n"
        "  - Type 'q' / 'quit' / 'exit' to exit\n"
        "  - Run 'uv run streamlit run app.py' for the live ERP dashboard & voice copilot"
    )


def main() -> None:
    """Run the interactive text CLI fallback for the retail store RAG assistant."""
    project_variables = load_config()["project_var"]
    db_path = project_variables.get("erp_db_path", "erp_inventory.db")
    catalog_path = project_variables.get("catalog_path", "archive/shop-product-catalog.csv")
    ensure_erp_db(db_path=db_path, catalog_path=catalog_path)

    chain = build_assistant_chain(
        project_variables["google_model"],
        temperature=project_variables.get("temperature"),
    )

    store_id = STORES[0]
    staff_role = "Floor Associate"
    chat_history = []

    print(f"Retail Store AI Assistant CLI ready (Store: {store_id}, Role: {staff_role}).")
    print("For live dashboard & voice input, run: uv run streamlit run app.py")

    while True:
        print("\n\n------------------")

        try:
            question = input("Enter your query (enter 'q' to exit): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

        if not question:
            continue

        normalized = normalize_command(question)
        if normalized in QUIT_COMMANDS:
            break
        if normalized in CLEAR_COMMANDS:
            chat_history.clear()
            print("Conversation history cleared.")
            continue
        if normalized == "help":
            print_commands()
            continue

        try:
            _, stream = ask_assistant_stream(
                question,
                chat_history,
                store_id=store_id,
                staff_role=staff_role,
                retriever=retriever,
                chain=chain,
                db_path=db_path,
            )

            answer_chunks = []
            for chunk in stream:
                print(chunk, end="", flush=True)
                answer_chunks.append(chunk)

            if answer_chunks:
                chat_history.extend(
                    [
                        HumanMessage(content=question),
                        AIMessage(content="".join(answer_chunks)),
                    ]
                )
        except (GoogleAPIError, ServerError) as e:
            print(
                f"\nGemini server error ({e.code}): Service temporarily unavailable. Please try again."
            )
        except Exception as e:
            print(f"\nSomething went wrong: {e}")


if __name__ == "__main__":
    main()
