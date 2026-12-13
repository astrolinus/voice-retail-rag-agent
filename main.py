import tomllib
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# Load settings from config.toml
def load_config() -> dict:
    with open("config.toml" , "rb") as f:
        return tomllib.load(f)
config = load_config()

ollama = config["ollama"]

# Initialize the local Ollama chat model
model = OllamaLLM(model=ollama["chat_model"])

# Prompt template guiding the assistant to answer using retrieved product info
template = """"
You are a retail store AI assistant that resolves the queries for the employees
working in the store.

Here are the relevant information about the query: {product_info}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)

# Combine the prompt template and LLM into a runnable chain
chain = prompt | model


# Interactive loop to accept employee queries until 'q' is entered
while True:
    print("\n\n------------------")

    question = input("Enter your query: ")
    if question == "q":
        break

    # Retrieve matching product details and generate a response
    product_info = retriever.invoke(question)
    results = chain.invoke({"product_info": product_info, "question":question})
    print(results)


