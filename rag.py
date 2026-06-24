from dotenv import load_dotenv
from openai import OpenAI
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
import os

load_dotenv()

# embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# connect existing collection
retriever = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name="pdf_collection",
    url="http://localhost:6333"
)

# Groq client
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)


def ask_question(query):

    # retrieve docs
    docs = retriever.similarity_search(
        query=query,
        k=4
    )

    # context
    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": """
                Answer ONLY from the provided context.
                If the answer is not available, say
                'I don't know.'
                """
            },
            {
                "role": "user",
                "content": f"""
                Context:

                {context}

                Question:

                {query}
                """
            }
        ]
    )

    return response.choices[0].message.content
