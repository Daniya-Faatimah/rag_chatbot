from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# Load FAISS vector DB
embedding = OpenAIEmbeddings()
db = FAISS.load_local("faiss_index", embedding, allow_dangerous_deserialization=True)

# RAG Chain: Retrieval + OpenAI
llm = OpenAI(temperature=0)
qa = RetrievalQA.from_chain_type(llm=llm, retriever=db.as_retriever())

# Chat loop
print("Chatbot ready! Ask something about the document.")
while True:
    query = input("->You: ")
    if query.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break
    response = qa.run(query)
    print("->Bot:", response)
