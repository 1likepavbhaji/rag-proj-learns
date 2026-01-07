# rag_chat.py
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pandas as pd
from langchain_community.docstore.document import Document
from langgraph.graph import StateGraph, START, END, MessagesState
import fitz
import os
import getpass
import torch
import textwrap
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Global variables
pdf_folder = "curriculum_pschool"
persist_dir = "vector_db"
vectordb = None
graph = None
chat_memory = []

# System prompt
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of context to answer questions. "
    "If you don't know the answer, just say that you don't know. "
    "You must use atleast 4 sentences for your answer. "
    "You MUST Mention page numbers and sources when using context."
)

# Define LangGraph state
class State(MessagesState):
    question: str
    context: str
    answer: str

def initialize_system():
    """Initialize the RAG system - call this first"""
    global vectordb, graph, chat_memory
    
    # Load PDFs
    pdf_texts = []
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            filepath = os.path.join(pdf_folder, filename)
            doc = fitz.open(filepath)
            for page_num, page in enumerate(doc, start=1):
                pdf_texts.append({
                    "source": filename,
                    "content": page.get_text(),
                    "page": page_num
                })
    
    # Split documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    
    docs = []
    for item in pdf_texts:
        chunks = splitter.split_text(item["content"])
        for chunk in chunks:
            docs.append(Document(page_content=chunk, metadata={"source": item["source"]}))
    
    # Check CUDA availability
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create embeddings
    embeds = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"}
    )
    
    # Load or create vector DB
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        vectordb = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeds
        )
        print("Loaded existing vector DB.")
    else:
        vectordb = Chroma.from_documents(
            documents=docs,
            embedding=embeds,
            persist_directory=persist_dir
        )
        vectordb.persist()
        print("Created new vector DB and persisted.")
    
    # Set up Groq API
    if "GROQ_API_KEY" not in os.environ:
        os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your Groq API key: ")
    
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        max_tokens=1500,
        reasoning_format=None
    )
    
    # Define nodes
    def node_retrieve(state: State):
        question = state["question"]
        docs = vectordb.similarity_search(question, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])
        return {"context": context}
    
    def node_last_question(state: State):
        q_lower = state["question"].lower()
        if "what did i ask before" in q_lower or "what question did i ask you before" in q_lower:
            human_msgs = [msg.content for msg in state["messages"] if isinstance(msg, HumanMessage)]
            previous_questions = human_msgs[:-1]
            if previous_questions:
                return {"answer": previous_questions[-1], "messages": []}
            else:
                return {"answer": "No previous question found.", "messages": []}
        return {}
    
    def node_answer(state: State):
        history = state["messages"]
        context = state["context"]
        question = state["question"]
        
        msgs = history + [
            SystemMessage(content=system_prompt),
            HumanMessage(content=context + "\n\nQuestion: " + question)
        ]
        resp = llm.invoke(msgs)
        return {"answer": resp.content, "messages": [AIMessage(content=resp.content)]}
    
    # Build LangGraph
    builder = StateGraph(State)
    builder.add_node(node_retrieve)
    builder.add_node(node_last_question)
    builder.add_node(node_answer)
    builder.add_edge(START, "node_retrieve")
    builder.add_edge("node_retrieve", "node_last_question")
    builder.add_edge("node_last_question", "node_answer")
    builder.add_edge("node_answer", END)
    graph = builder.compile()
    
    chat_memory = []
    print("System initialized successfully!")

def ask_question(question: str, wrap_width=100):
    """Ask a question to the RAG system"""
    global chat_memory, graph
    
    if graph is None:
        raise RuntimeError("System not initialized. Call initialize_system() first.")
    
    human_msg = HumanMessage(content=question)
    init_state = {"messages": chat_memory + [human_msg], "question": question}
    out = graph.invoke(init_state)
    
    # Append human + AI messages to memory
    chat_memory += [human_msg] + out.get("messages", [])
    
    # Wrap the answer nicely
    answer = out["answer"]
    return "\n".join(textwrap.wrap(answer, width=wrap_width))

# Main execution block (runs only when executed directly)
if __name__ == "__main__":
    initialize_system()
    
    # Example question
    question = "what is the shape for this month?"
    answer = ask_question(question)
    print("Answer:", answer)