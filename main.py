import tomllib
from dotenv import load_dotenv
from google.genai.errors import ServerError
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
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

# Prompt template guiding the assistant to answer using retrieved product info
template = """
You are a retail store AI assistant that resolves the queries for the employees
working in the store.

Here are the relevant information about the query: {product_info}

Here is the question to answer: {question}
"""

# Convert the raw string into a LangChain prompt template
prompt = ChatPromptTemplate.from_template(template)

# Pipe the prompt into the Gemini model and parse the output as plain text
chain = prompt | model | StrOutputParser()

# Interactive loop to accept employee queries until 'q' is entered
while True:
    print("\n\n------------------")

    question = input("Enter your query (enter 'q' to exit): ")
    if question == "q":
        break

    try:
        # Retrieve relevant product records from the vector store
        product_info = retriever.invoke(question)

        # Pass the retrieved context and user question through the chain to get an answer
        for chunk in chain.stream({"product_info": product_info, "question": question}):
            print(chunk, end="", flush=True)
    except (GoogleAPIError, ServerError) as e:
        print(f"\nGemini server error ({e.code}): Service temporarily unavailable. Please try again.")
    except Exception as e:
        print(f"\nSomething went wrong: {e}")
