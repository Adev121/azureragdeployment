from fastapi import FastAPI
from pydantic import BaseModel
from langchain_google_genai import GoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from fastapi.middleware.cors import CORSMiddleware
import os
from dotenv import load_dotenv
import uvicorn

# =========================
# 🔹 ENV + APP SETUP
# =========================
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set Gemini API Key
os.environ['GEMINI_API_KEY'] = os.getenv('GEMINI_API_KEY', '')

# =========================
# 🔹 LLM SETUP
# =========================

llm = GoogleGenerativeAI(
    model='gemini-2.5-flash',
    temperature=0.5
)

# =========================
# 🔹 LOAD RAG DATA (SAFE)
# =========================

retriever = None

try:
    if os.path.exists("data/document.pdf"):
        loader = PyPDFLoader("data/document.pdf")
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(documents)

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vectorstore = FAISS.from_documents(chunks, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        print("✅ RAG Loaded Successfully")

    else:
        print("⚠️ No PDF found. Running without RAG.")

except Exception as e:
    print(f"❌ RAG Load Error: {e}")
    retriever = None

# =========================
# 🔹 RAG CHAIN (SAFE)
# =========================

rag_chain = None

if retriever:
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", "Rephrase follow-up questions into standalone questions."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer strictly using context. If not found, say I don't know.\n\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])

    qa_chain = create_stuff_documents_chain(llm, qa_prompt)

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        qa_chain
    )

# =========================
# 🔹 MEMORY
# =========================

chat_sessions = {}

# =========================
# 🔹 REQUEST MODEL
# =========================

class ChatRequest(BaseModel):
    message: str
    session_id: str

# =========================
# 🔹 API ENDPOINTS
# =========================

@app.get("/")
def home():
    return {"message": "Chatbot API is running 🚀"}

@app.post("/chat")
def chat(req: ChatRequest):

    if req.session_id not in chat_sessions:
        chat_sessions[req.session_id] = []

    chat_history = chat_sessions[req.session_id]

    try:
        if rag_chain:
            result = rag_chain.invoke({
                "input": req.message,
                "chat_history": chat_history
            })
            answer = result["answer"]
        else:
            # fallback (no RAG)
            answer = llm.invoke(req.message)

    except Exception as e:
        answer = f"Error: {str(e)}"

    # Save memory
    chat_history.append(HumanMessage(content=req.message))
    chat_history.append(AIMessage(content=answer))

    return {"answer": answer}

# =========================
# 🔹 RUN APP
# =========================

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000)