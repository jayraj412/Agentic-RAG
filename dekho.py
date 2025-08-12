from dotenv import load_dotenv
load_dotenv()

import os
from langchain.chat_models import init_chat_model
from langsmith.client import Client
from langsmith import traceable

# Optional sanity check
print("Using project:", os.getenv("LANGCHAIN_PROJECT"))

# Make sure tracing is active
os.environ["LANGCHAIN_TRACING_V2"] = "true"

# This will pull from LANGCHAIN_PROJECT in the env
client = Client()

# Use LangChain's unified model initialization (Groq in this case)
llm = init_chat_model(
    model="llama3-8b-8192",
    model_provider="groq",
    temperature=0
)

@traceable(name="groq-init-test")
def ask_llm(query):
    return llm.invoke(query)

response = ask_llm("What is Agentic RAG?")
print("Response:", response.content)
