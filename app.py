
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_core.vectorstores import InMemoryVectorStore


# -----------------------------------
# 1. Load environment variables
# -----------------------------------

load_dotenv()

st.set_page_config(
    page_title="PDF Question Answering",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF Question & Answer")
st.write("Upload a PDF and ask questions about its content.")


# -----------------------------------
# 2. Check API key
# -----------------------------------

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_MODEL_NAME = os.getenv(
    "GOOGLE_MODEL_NAME",
    "gemini-2.5-flash"
)

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY not found in .env file.")
    st.stop()


# -----------------------------------
# 3. Initialize Gemini models
# -----------------------------------

@st.cache_resource
def load_models():

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001"
    )

    llm = ChatGoogleGenerativeAI(
        model=GOOGLE_MODEL_NAME,
        temperature=0
    )

    return embeddings, llm


try:
    embeddings, llm = load_models()

except Exception as e:
    st.error(f"Model initialization error: {e}")
    st.stop()


# -----------------------------------
# 4. Initialize session state
# -----------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None


# -----------------------------------
# 5. Extract text and create vectors
# -----------------------------------

def doc_process(file_path):

    # Load PDF
    loader = PyPDFLoader(file_path)

    docs = loader.load()

    if not docs:
        raise ValueError("No pages found in PDF.")

    # Split document
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    splits = text_splitter.split_documents(docs)

    if not splits:
        raise ValueError(
            "No readable text found in the PDF."
        )

    st.write(f"Pages loaded: {len(docs)}")
    st.write(f"Chunks created: {len(splits)}")

    # Create vector store
    vectorstore = InMemoryVectorStore.from_documents(
        documents=splits,
        embedding=embeddings
    )

    return vectorstore


# -----------------------------------
# 6. Extract plain text from Gemini
# -----------------------------------

def extract_answer(result):

    content = result.content

    # Case 1: Normal string response
    if isinstance(content, str):
        return content

    # Case 2: List of content blocks
    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))

            elif isinstance(block, str):
                text_parts.append(block)

        return "\n".join(text_parts)

    return str(content)


# -----------------------------------
# 7. Upload PDF
# -----------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    # Process only a new upload
    if (
        st.session_state.uploaded_file
        != uploaded_file.file_id
    ):

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getvalue()
                )

                temp_path = temp_file.name

            try:

                with st.spinner(
                    "Reading and processing your PDF..."
                ):

                    vectorstore = doc_process(temp_path)

                st.session_state.vectorstore = vectorstore

                st.session_state.uploaded_file = (
                    uploaded_file.file_id
                )

                st.session_state.messages = []

                st.success(
                    "PDF uploaded and processed successfully!"
                )

            finally:

                if os.path.exists(temp_path):
                    os.remove(temp_path)

        except Exception as e:

            st.error(f"PDF processing error: {e}")


# -----------------------------------
# 8. Chat interface
# -----------------------------------

if st.session_state.vectorstore is not None:

    st.divider()

    st.subheader("💬 Chat with your PDF")

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Get user question
    query = st.chat_input(
        "Ask something about your PDF..."
    )

    if query:

        # Display user message
        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.markdown(query)

        try:

            # -----------------------------------
            # 9. Similarity search
            # -----------------------------------

            with st.spinner(
                "Searching relevant document content..."
            ):

                docs = (
                    st.session_state.vectorstore
                    .similarity_search(
                        query,
                        k=4
                    )
                )

            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )

            # -----------------------------------
            # 10. Create RAG prompt
            # -----------------------------------

            prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the user's question using ONLY the
provided document context.

Instructions:
1. Give a clear and accurate answer.
2. Do not invent information.
3. If the answer is not available in the context,
   respond with "I don't know based on the document."
4. Do not repeat the question.
5. Keep the answer relevant and concise.

Document Context:
{context}

User Question:
{query}

Answer:
"""

            # -----------------------------------
            # 11. Generate Gemini response
            # -----------------------------------

            with st.chat_message("assistant"):

                with st.spinner(
                    "Generating answer..."
                ):

                    result = llm.invoke(prompt)

                    # Extract only text content
                    answer = extract_answer(result)

                    if not answer.strip():
                        answer = "No text answer was returned."

                st.markdown(answer)

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            st.error(
                f"Error generating answer: {str(e)}"
            )


# -----------------------------------
# 12. Reset application
# -----------------------------------

if st.session_state.vectorstore is not None:

    if st.button("🗑️ Reset document and chat"):

        st.session_state.vectorstore = None
        st.session_state.messages = []
        st.session_state.uploaded_file = None

        st.rerun()
