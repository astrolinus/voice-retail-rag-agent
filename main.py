import tomllib
from dotenv import load_dotenv
from google.genai.errors import ServerError
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleAPIError
from vector import retriever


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

# Store ongoing conversation turns in memory for follow-up context
chat_history = []

# Interactive loop to accept employee queries until 'q' is entered
while True:
    print("\n\n------------------")

    question = input("Enter your query (enter 'q' to exit): ").strip()
    if question == "q":
        break
    if not question:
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
        print(f"\nGemini server error ({e.code}): Service temporarily unavailable. Please try again.")
    except Exception as e:
        print(f"\nSomething went wrong: {e}")
