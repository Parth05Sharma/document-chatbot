import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings 
from langchain_groq import ChatGroq 

def process_pdf(file_path):
    # 1. Load the PDF document text
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    
    # 2. Chop the long text into manageable paragraphs (chunks)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # 3. Turn those text chunks into mathematical map points (Embeddings)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 4. Save those points into a local search index (FAISS Vector Store)
    vector_store = FAISS.from_documents(splits, embeddings)
    
    return vector_store

def get_rag_response(user_query, vector_store):
    # 1. Find the top 3 most relevant paragraphs matching the user's question
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    retrieved_docs = retriever.invoke(user_query)
    
    # Glue the text from those paragraphs together
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    # 2. Write strict rules telling the AI to only use the retrieved text
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. Do not make things up.\n\n"
        f"Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # 3. Set up the Llama 3 AI Brain via Groq
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    
    chain = prompt | llm
    response = chain.invoke({"input": user_query})
    
    return response.content, retrieved_docs