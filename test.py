import os
import pandas as pd
from PyPDF2 import PdfReader
import streamlit as st
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Load API key
load_dotenv()

# Sidebar config
st.set_page_config(page_title="Financial Data Chatbot", layout="wide")
st.sidebar.header("Upload Documents")

# Upload files
uploaded_pdfs = st.sidebar.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
uploaded_csvs = st.sidebar.file_uploader("Upload CSV(s)", type="csv", accept_multiple_files=True)

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None


def load_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text


def load_csv(file):
    df = pd.read_csv(file)
    return df.to_string()


if st.sidebar.button("Process Documents"):
    with st.spinner("Processing documents..."):
        docs = []

        # Extract text from PDFs
        for pdf in uploaded_pdfs or []:
            docs.append(load_pdf(pdf))

        # Extract text from CSVs
        for csv in uploaded_csvs or []:
            docs.append(load_csv(csv))

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents(docs)

        # Build vector store
        embeddings = OpenAIEmbeddings()
        vectorstore = FAISS.from_documents(chunks, embeddings)

        # Create QA chain
        retriever = vectorstore.as_retriever()
        st.session_state.qa_chain = RetrievalQA.from_chain_type(
            llm=ChatOpenAI(model_name="gpt-4o-mini", temperature=0),
            retriever=retriever
        )

    st.success("Documents processed successfully! You can now start asking questions.")

st.title("Financial Data Chatbot (RAG)")

if st.session_state.qa_chain:
    query = st.text_input("Ask a question about your data:")
    if query:
        with st.spinner("Thinking..."):
            response = st.session_state.qa_chain.run(query)
        st.markdown(f"**Answer:**\n\n{response}")
else:
    st.info("Please upload and process documents to start chatting.")


