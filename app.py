from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import Ollama
import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

# LangSmith tracking
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "QnA Chatbot With Ollama"

# Prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries."),
        ("user", "Question: {question}")
    ]
)

def generate_response(question, llm_model, temperature, max_tokens):
    
    llm = Ollama(
        model=llm_model,
        temperature=temperature,
        num_predict=max_tokens
    )
    
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    
    return chain.invoke({"question": question})

# UI
st.title("Enhanced Q&A Chatbot With Ollama")

# Sidebar
st.sidebar.title("Settings")

llm_model = st.sidebar.selectbox(
    "Select Model",
    ["phi3"]
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max Tokens", 50, 500, 150)

# Input
st.write("Ask any question")
user_input = st.text_input("You:")

# Output
if user_input:
    response = generate_response(user_input, llm_model, temperature, max_tokens)
    st.write(response)
else:
    st.write("Please provide the query")