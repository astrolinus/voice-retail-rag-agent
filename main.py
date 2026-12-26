import tomllib
from dotenv import load_dotenv
from google.genai.errors import ServerError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleAPIError
from vector import retriever
from voice import VoiceInputError, WhisperTranscriber, parse_voice_command


# Load settings from config.toml
def load_config() -> dict:
    with open("config.toml", "rb") as f:
        return tomllib.load(f)


# Load the variables from config file
config = load_config()

# Load environment variables
load_dotenv()

# Read project settings and initialize the Gemini chat model
project_variables = config["project_var"]

model = ChatGoogleGenerativeAI(
    model=project_variables["google_model"]
)

# Prompt template with system context, conversation history, and current question
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a retail store AI assistant that resolves the queries for the employees "
            "working in the store.\n\n"
            "Here are the relevant information about the query: {product_info}",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ]
)

# Pipe the prompt into the Gemini model and parse the output as plain text
chain = prompt | model | StrOutputParser()


def print_commands() -> None:
#Display supported text and voice controls.
    print(
        "Voice & text commands:\n"
        "  - Press Enter (or type '/voice') to start voice recording, then Enter to stop\n"
        "  - Say or type 'clear' / 'clear history' to reset conversation context\n"
        "  - Say or type 'quit' / 'exit' (or type 'q') to exit\n"
        "  - Say or type 'help' to show this list"
    )


def get_query_input(transcriber: WhisperTranscriber) -> str | None:
    
    #Read a typed query or capture and transcribe a voice command via Whisper.
    raw_input = input(
        "Enter your query (press Enter for voice, 'q' to exit): "
    ).strip()
    if not raw_input or raw_input.lower() == "/voice":
        question = transcriber.listen_and_transcribe()
        if not question:
            print("No speech detected. Please try again.")
            return None
        print(f"You said: {question}")
        return question
    return raw_input


def main() -> None:
    """Run the interactive retail assistant CLI with text and voice input."""
    whisper_model = project_variables.get("whisper_model", "base")
    whisper_language = project_variables.get("whisper_language") or None
    transcriber = WhisperTranscriber(
        model_name=whisper_model,
        language=whisper_language,
    )

    # Store ongoing conversation turns in memory for follow-up context
    chat_history = []

    print(
        f"Retail Store AI Assistant ready (Whisper '{whisper_model}' voice input enabled)."
    )
    print(
        "Type a query, or press Enter to speak. Commands: 'clear', 'help', 'q'."
    )

    # Interactive loop to accept employee queries until a quit command is given
    while True:
        print("\n\n------------------")

        try:
            question = get_query_input(transcriber)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
        except VoiceInputError as e:
            print(f"\nVoice input error: {e}")
            continue

        if question is None:
            continue

        command = parse_voice_command(question)
        if command.action == "quit":
            break
        if command.action == "clear":
            chat_history.clear()
            print("Conversation history cleared.")
            continue
        if command.action == "help":
            print_commands()
            continue

        try:
            # Retrieve relevant product records from the vector store
            product_info = retriever.invoke(command.text)

            # Stream the answer while passing recent chat history for context awareness
            answer_chunks = []
            for chunk in chain.stream(
                {
                    "product_info": product_info,
                    "chat_history": chat_history[-10:],
                    "question": command.text,
                }
            ):
                print(chunk, end="", flush=True)
                answer_chunks.append(chunk)

            # Save the completed turn so follow-up questions remember earlier context
            if answer_chunks:
                chat_history.extend(
                    [
                        HumanMessage(content=command.text),
                        AIMessage(content="".join(answer_chunks)),
                    ]
                )
        except (GoogleAPIError, ServerError) as e:
            print(f"\nGemini server error ({e.code}): Service temporarily unavailable. Please try again.")

        except Exception as e:
            print(f"\nSomething went wrong: {e}")


if __name__ == "__main__":
    main()
