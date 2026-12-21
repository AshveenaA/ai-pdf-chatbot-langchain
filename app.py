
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


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="Conversational PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Conversational PDF Chatbot")

st.write(
    "Upload your PDF and ask questions. "
    "The chatbot remembers your previous conversation."
)


# ==========================================
# 2. CHECK GOOGLE API KEY
# ==========================================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

GOOGLE_MODEL_NAME = os.getenv(
    "GOOGLE_MODEL_NAME",
    "gemini-2.5-flash"
)

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY is missing in your .env file.")
    st.stop()


# ==========================================
# 3. INITIALIZE GEMINI MODELS
# ==========================================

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


# ==========================================
# 4. INITIALIZE SESSION STATE
# ==========================================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_file_id" not in st.session_state:
    st.session_state.uploaded_file_id = None


# ==========================================
# 5. DOCUMENT PROCESSING FUNCTION
# ==========================================

def doc_process(file_path):

    # Load PDF
    loader = PyPDFLoader(file_path)

    docs = loader.load()

    if not docs:
        raise ValueError("No pages found in PDF.")

    # Split document into chunks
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

    # Create embeddings and vector store
    vectorstore = InMemoryVectorStore.from_documents(
        documents=splits,
        embedding=embeddings
    )

    return vectorstore


# ==========================================
# 6. EXTRACT TEXT FROM GEMINI RESPONSE
# ==========================================

def extract_answer(result):

    content = result.content

    # Normal text response
    if isinstance(content, str):
        return content

    # Structured response
    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":

                    text_parts.append(
                        block.get("text", "")
                    )

            elif isinstance(block, str):

                text_parts.append(block)

        return "\n".join(text_parts)

    return str(content)


# ==========================================
# 7. CONVERSATION HISTORY FUNCTION
# ==========================================

def get_conversation_history():

    history = []

    for message in st.session_state.messages:

        role = message["role"]

        content = message["content"]

        history.append(
            f"{role.upper()}: {content}"
        )

    return "\n".join(history)


# ==========================================
# 8. PDF UPLOAD SECTION
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    # Identify uploaded file using its content
    import hashlib

    file_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    # Process only when a new PDF is uploaded
    if file_hash != st.session_state.uploaded_file_id:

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
                    "Processing your PDF..."
                ):

                    vectorstore = doc_process(temp_path)

                st.session_state.vectorstore = vectorstore

                st.session_state.uploaded_file_id = file_hash

                # Clear old conversation for new PDF
                st.session_state.messages = []

                st.success(
                    "PDF uploaded and processed successfully!"
                )

            finally:

                if os.path.exists(temp_path):
                    os.remove(temp_path)

        except Exception as e:

            st.error(
                f"PDF processing error: {str(e)}"
            )


# ==========================================
# 9. CHAT INTERFACE
# ==========================================

if st.session_state.vectorstore is not None:

    st.divider()

    st.subheader("💬 Chat with your PDF")

    # Display previous conversation
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # User input
    query = st.chat_input(
        "Ask a question about your PDF or conversation..."
    )

    if query:

        # Save user question
        st.session_state.messages.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):

            st.markdown(query)

        try:

            # ==================================
            # 10. GET CONVERSATION HISTORY
            # ==================================

            # Exclude current question because it is
            # already stored in messages.
            history = get_conversation_history()

            # ==================================
            # 11. RETRIEVE RELEVANT PDF CONTENT
            # ==================================

            with st.spinner(
                "Searching your PDF..."
            ):

                docs = st.session_state.vectorstore.similarity_search(
                    query,
                    k=4
                )

            context = "\n\n".join(
                doc.page_content
                for doc in docs
            )

            # ==================================
            # 12. CREATE CONVERSATIONAL RAG PROMPT
            # ==================================

            prompt = f"""
You are an intelligent conversational PDF assistant.

You have access to:
1. The uploaded PDF document.
2. The previous conversation history.

CONVERSATION HISTORY:
{history}

RETRIEVED DOCUMENT CONTEXT:
{context}

CURRENT USER QUESTION:
{query}


INSTRUCTIONS:

1. Understand the user's current question.

2. If the user asks about previous questions,
   previous answers, or conversation details,
   use the CONVERSATION HISTORY.

3. If the user asks about the uploaded PDF,
   use the RETRIEVED DOCUMENT CONTEXT.

4. If the user uses references such as:
   "it", "that", "this", "the first question",
   or "what I asked before", understand them
   using conversation history.

5. If the user asks a follow-up question about
   something discussed earlier, use both the
   conversation history and relevant PDF context.

6. Do not invent information.

7. For PDF questions, if the answer is not
   available in the document context, say:
   "I don't know based on the document."

8. Answer clearly and directly.

9. Do not repeat the user's question.

10. Do not display Python dictionaries, metadata,
    signatures, or raw response structures.


ANSWER:
"""

            # ==================================
            # 13. GENERATE GEMINI RESPONSE
            # ==================================

            with st.chat_message("assistant"):

                with st.spinner(
                    "Generating answer..."
                ):

                    result = llm.invoke(prompt)

                    answer = extract_answer(result)

                    if not answer.strip():

                        answer = (
                            "Sorry, I couldn't generate "
                            "a text response."
                        )

                st.markdown(answer)

            # ==================================
            # 14. SAVE ASSISTANT RESPONSE
            # ==================================

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            st.error(
                f"Error generating answer: {str(e)}"
            )


# ==========================================
# 15. RESET CHAT AND DOCUMENT
# ==========================================

if st.session_state.vectorstore is not None:

    st.divider()

    if st.button("🗑️ Reset document and conversation"):

        st.session_state.vectorstore = None

        st.session_state.messages = []

        st.session_state.uploaded_file_id = None

        st.rerun()
