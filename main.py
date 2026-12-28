from google.genai.errors import ServerError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai.chat_models import GoogleAPIError

from rag import build_rag_chain, get_retriever, load_config
from voice import CLEAR_COMMANDS, QUIT_COMMANDS, normalize_command


def print_commands() -> None:
    """Display supported text CLI commands."""
    print(
        "Commands:\n"
        "  - Type any product query to ask the assistant\n"
        "  - Type 'clear' / 'clear history' to reset conversation context\n"
        "  - Type 'help' to show this list\n"
        "  - Type 'q' / 'quit' / 'exit' to exit\n"
        "  - Run 'uv run streamlit run app.py' for the web UI with voice commands"
    )


def main() -> None:
    """Run the interactive text CLI for the retail store RAG assistant."""
    config = load_config()
    project_variables = config["project_var"]
    retriever = get_retriever()
    chain = build_rag_chain(
        project_variables["google_model"],
        temperature=project_variables.get("temperature"),
    )

    # Store ongoing conversation turns in memory for follow-up context
    chat_history = []

    print("Retail Store AI Assistant CLI ready.")
    print("For voice input (st.audio_input + Whisper), run: uv run streamlit run app.py")

    # Interactive loop to accept employee queries until a quit command is entered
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
            # Retrieve relevant product records from the vector store
            product_info = retriever.invoke(question)

            # Stream the answer while passing recent chat history for context awareness
            answer_chunks = []
            for chunk in chain.stream(
                {
                    "product_info": product_info,
                    "chat_history": chat_history[-10:],
                    "question": question,
                }
            ):
                print(chunk, end="", flush=True)
                answer_chunks.append(chunk)

            # Save the completed turn so follow-up questions remember earlier context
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
