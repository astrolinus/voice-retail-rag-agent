import os
import pandas as pd
import tomllib
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


# Load settings from config.toml
def load_config() -> dict:
    with open("config.toml", "rb") as f:
        return tomllib.load(f)


config = load_config()
project_variables = config["project_var"]

# Initialize the Hugging Face embedding model used to vectorize product text
embeddings = HuggingFaceEmbeddings(
    model_name=project_variables["embeddings_model"]
)

db_location = "./Chroma_langchain_db"

# Only build and populate the vector database if it doesn't exist yet
add_documents = not os.path.exists(db_location)

if add_documents:
    # Read the product catalog dataset and fill missing values
    df = pd.read_csv("archive/shop-product-catalog.csv")
    df = df.fillna("")

    documents = []
    doc_ids = []

    # Convert each catalog row into a LangChain Document with searchable text and metadata
    for i, row in df.iterrows():
        document = Document(
            page_content=row["ProductName"] + " " + row["Description"],
            metadata={
                "Price": row["Price"],
                "Brand": row["ProductBrand"],
                "ProductID": row["ProductID"],
                "Colour": row["PrimaryColor"],
                "Gender": row["Gender"],
            },
            id=str(i),
        )
        doc_ids.append(str(i))
        documents.append(document)

# Connect to (or create) the persistent Chroma vector store
vector_store = Chroma(
    collection_name="Product_Details",
    persist_directory=db_location,
    embedding_function=embeddings,
)

# Add documents to the database on the first run
if add_documents:
    vector_store.add_documents(documents=documents, ids=doc_ids)

# Expose a retriever that fetches the top 5 most relevant products per query
retriever = vector_store.as_retriever(
    search_kwargs={"k": 25},
)
