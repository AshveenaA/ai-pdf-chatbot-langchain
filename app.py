import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.vectorstores import InMemoryVectorStore

##doc loading
loader = PyPDFLoader("./nature.pdf")
docs=loader.load()
print(len(docs))

##splitting/chunking
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0)
splits = text_splitter.split_documents(docs)

print(f"Pages loaded: {len(docs)}")
print(f"Chunks created: {len(splits)}")

for i, chunk in enumerate(splits, start=1):
    print(f"\n--- Chunk {i} ---")
    print(chunk.page_content)

##embedding
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = InMemoryVectorStore.from_documents(splits, embeddings)

##user query
query = "Should we protect nature ?"
results=vectorstore.similarity_search(query, k=1)

##make all the context and send to the LLM

context=""
for result in results:
    context = result.page_content
    print(f"\n--- Context ---")
    print(result.page_content)
    

prompt=f"""
You are a helpful assistant. Use the following context to answer the question below. If the context does not contain the answer, say "I don't know".  

Context:
{context}
Question: {query}
"""

##chat
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GOOGLE_MODEL_NAME"),
    temperature=0.2,
)
response = llm.invoke(prompt)
print(response.content)


