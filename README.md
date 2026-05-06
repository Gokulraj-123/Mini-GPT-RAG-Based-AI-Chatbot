# Mini-GPT-RAG-Based-AI-Chatbot
Mini GPT is a Retrieval-Augmented Generation (RAG) based AI chatbot that answers user queries using custom documents such as PDFs. Instead of relying only on pre-trained knowledge, it retrieves relevant information from documents and generates accurate, context-aware responses.

# Features
1. Upload and process PDF documents
2. Semantic search using vector embeddings
3. AI-powered question answering
4. FastAPI backend for API handling
5. Reduced hallucination using RAG pipeline
6. Scalable and production-ready architecture

# Tech Stack
Python
FastAPI
FAISS (Vector Database)
LangChain
OpenAI API
PyPDF


# How It Works (RAG Pipeline)
Documents are loaded and split into smaller chunks
Each chunk is converted into vector embeddings
Embeddings are stored in FAISS
User query is converted into embedding
Similar documents are retrieved
LLM generates answer based on retrieved context

# Installation
git clone https://github.com/your-username/mini-gpt-rag-chatbot.git
cd mini-gpt-rag-chatbot
pip install -r requirements.txt

# Run the Project
uvicorn main:app --reload
Open in browser:

http://127.0.0.1:8000/ask?query=your_question
