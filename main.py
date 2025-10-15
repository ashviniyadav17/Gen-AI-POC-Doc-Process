import os
from dotenv import load_dotenv
from PIL import Image
from langchain_openai import OpenAI, OpenAIEmbeddings, ChatOpenAI
#from langchain_pinecone import PineconeVectorStore
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.retrieval import create_retrieval_chain
from langchain.document_loaders import PyPDFLoader, CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
#from langchain.vectorstores import Chroma
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
import tempfile


load_dotenv()

import streamlit as st



st.set_page_config(
    page_title="Financial Data Processing",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.html(
    """
    <style>
    .stChatMessage:has(.user-message-marker) {
        flex-direction: row-reverse;
        text-align: right;
    }
    </style>
    """
)

image = Image.open(os.path.expanduser("~/Downloads/photo.png"))

with st.sidebar:
    st.image(image, width=100)
    st.markdown("**Ashvini Pravin Yadav**")
    st.caption("ashvini.vetal@3pillarglobal.com")
    #st.file_uploader("Upload PDF file", type="pdf")
    #st.file_uploader("Upload CSV file", type="csv")

st.header("Financial Data Processing")

# Initialize session state
if "chat_answers_history" not in st.session_state:
    st.session_state["chat_answers_history"] = []
    st.session_state["user_prompt_history"] = []
    st.session_state["chat_history"] = []

uploaded_files = st.file_uploader(
    "Upload PDFs or CSVs", type=["pdf", "csv"], accept_multiple_files=True
)

embeddings = OpenAIEmbeddings()

if uploaded_files:
    with st.spinner("Uploading file..."):
        all_documents = []

        for file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                tmp_file.write(file.read())
                tmp_file_path = tmp_file.name

            if file.type == "application/pdf":
                loader = PyPDFLoader(tmp_file_path)
            elif file.type == "text/csv":
                loader = CSVLoader(tmp_file_path)
            else:
                st.warning(f"Skipped unsupported file: {file.name}")
                continue

            docs = loader.load()
            # for doc in docs:
            #     print(f"Page Content: {doc.page_content}")
            #     print(f"Metadata: {doc.metadata}")
            #     print("---")
            all_documents.extend(docs)

        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=30, separator="\n")

        docs = text_splitter.split_documents(documents=all_documents)

        vectorstore = FAISS.from_documents(docs, embeddings)
        vectorstore.save_local("faiss_index_react")
        st.success(f"Vector store updated with {len(uploaded_files)} file(s)")


# def clear_input():
#     st.session_state.user_input_text = ""

prompt=st.text_input(
    "Ask Questions",
    key="user_input_text",
    placeholder="Enter your prompt here...",
    #on_change=clear_input
)

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.0)

if prompt:
    with st.spinner("Generating response..."):
        new_vectorstore = FAISS.load_local("faiss_index_react", embeddings, allow_dangerous_deserialization=True)

        retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
        combine_docs_chain = create_stuff_documents_chain(
            llm, retrieval_qa_chat_prompt
        )

        rephrase_prompt = hub.pull("langchain-ai/chat-langchain-rephrase")
        history_aware_retriever = create_history_aware_retriever(
            llm, new_vectorstore.as_retriever(), prompt=rephrase_prompt
        )

        retrieval_chain = create_retrieval_chain(
            history_aware_retriever, combine_docs_chain
        )

        result = retrieval_chain.invoke(input={"input": prompt, "chat_history": st.session_state["chat_history"]})
        generated_response = {
            "query": result["input"],
            "result": result["answer"],
            "source_document": result["context"]
        }

        formatted_response=f"{generated_response['result']}"
        st.session_state["user_prompt_history"].append(prompt)
        st.session_state["chat_answers_history"].append(formatted_response)
        st.session_state["chat_history"].append(("human", prompt))
        st.session_state["chat_history"].append(("ai", generated_response["result"]))


# Display chat history
if st.session_state["chat_answers_history"]:
    for generated_response, user_query in zip(
        st.session_state["chat_answers_history"],
        st.session_state["user_prompt_history"],
    ):
        #st.chat_message("user").html("<span class='user-message-marker'></span>").write(user_query)
        with st.chat_message("user"):
            st.html("<span class='user-message-marker'></span>")
            st.write(user_query)

        #st.chat_message("assistant").write(generated_response)
        with st.chat_message("assistant"):
            st.write(generated_response)



# if 'user_input_text' in st.session_state:
#         st.session_state.user_input_text = ""



