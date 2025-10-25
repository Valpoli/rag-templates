import base64
import shutil
import time

import streamlit as st
from ingestion import ingestion_pipeline, number_of_calls
from prompts import get_welcome
from rag import rag_pipeline

logo_left_path = "./assets/parrot.svg"

# Title
st.title("Personal Rag Assistant")


# Logo image left / right
def image_to_base64(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()


logo_left_base64 = image_to_base64(logo_left_path)

st.markdown(
    f"""
    <style>
    .logo-right-1 {{
        position: fixed;
        top: 90px;
        right: 37px;
        width: 160px;
    }}
    </style>
    <img src="data:image/svg+xml;base64,{logo_left_base64}" class="logo-right-1">
    """,
    unsafe_allow_html=True,
)

if st.sidebar.button("Clean History"):
    st.session_state.messages = [{"role": "assistant", "content": get_welcome}]

st.sidebar.markdown("<h2>Choose your documentation</h2>", unsafe_allow_html=True)

# Button to upload a PDF file
uploaded_file = st.sidebar.file_uploader("Choose a PDF and click on upload", type=["pdf"])

if "rdy_to_upload" not in st.session_state:
    st.session_state.rdy_to_upload = False

# Initialize the document_uploaded state in session_state if not already present
if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

# Upload button
if uploaded_file is not None:
    if st.sidebar.button("Upload PDF"):
        destination_path = "documents/doc.pdf"
        with open(destination_path, "wb") as f:
            shutil.copyfileobj(uploaded_file, f)
        st.session_state.messages = [{"role": "assistant", "content": get_welcome}]
        st.session_state.rdy_to_upload = True

if st.session_state.rdy_to_upload:
    if st.sidebar.button("Expected Number of Calls"):
        calls = number_of_calls("doc.pdf")
        st.sidebar.write("expected API calls: " + str(calls))

    if st.sidebar.button("Process PDF"):
        with st.spinner("Uploading PDF..."):
            ingestion_pipeline("doc.pdf")
            st.session_state.document_uploaded = True


def get_answer(prompt):
    answer = rag_pipeline(prompt)
    for word in answer.split(" "):
        yield word + " "
        time.sleep(0.02)


# Initialize session state for messages if not already done
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": get_welcome}]

# Display the messages from the chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


def handle_message(prompt):
    loading_message = st.info("Loading ...")
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response = st.write_stream(get_answer(prompt))

    loading_message.empty()
    st.session_state.messages.append({"role": "assistant", "content": response})


# Disable chat input if no document has been uploaded
if not st.session_state.document_uploaded:
    st.info("Please upload a PDF to start using RAG")
    st.chat_input("ask your question", disabled=True)
else:
    if prompt := st.chat_input("ask your question"):
        handle_message(prompt)
