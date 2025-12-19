import os
import streamlit as st
import pickle
import time
import langchain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.chains.qa_with_sources.loading import load_qa_with_sources_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import UnstructuredURLLoader
from langchain.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import nest_asyncio


from dotenv import load_dotenv
load_dotenv()
nest_asyncio.apply()
st.title("Web Research Tool")
st.sidebar.title("Website URLs")
llm=ChatGoogleGenerativeAI(model="gemini-1.5-flash",temperature=0.9,google_api_key=os.getenv("GOOGLE_API_KEY"), max_tokens=500)

urls=[]
for i in range(3):
    url=st.sidebar.text_input(f"URL {i+1}")
    if url:
        urls.append(url)

process_url_clicked=st.sidebar.button("Process URLs")
file_path="faiss_store"


main_placeholder=st.empty()

if process_url_clicked:
    # 1. Load Data
    loader=UnstructuredURLLoader(urls=urls)
    main_placeholder.text("Data Loading... Started..")
    data=loader.load()
    
    #2. split data
    text_splitter=RecursiveCharacterTextSplitter(separators=["\n\n", "\n", " ", ""], chunk_size=1000)
    main_placeholder.text("Text Splitter... Started...")
    docs=text_splitter.split_documents(data)
    
    # 3. Create Embeddings
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001",google_api_key=os.getenv("GOOGLE_API_KEY"))
    main_placeholder.text("Embedding Vector Started Building ...")
    
    vectorstore_gemini=FAISS.from_documents(docs,embeddings)
    
    # 4. Saving Vector Store
    vectorstore_gemini.save_local(file_path)
    st.success("Vector Store Built and Saved Successfully")

query=main_placeholder.text_input("Question: ")
if query:
    if os.path.exists(file_path):
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001",google_api_key=os.getenv("GOOGLE_API_KEY"))
        vectorstore=FAISS.load_local(file_path,embeddings,allow_dangerous_deserialization=True)
        
        chain=RetrievalQAWithSourcesChain.from_llm(llm=llm,retriever=vectorstore.as_retriever())
        result=chain({"question":query},return_only_outputs=True)
        
        st.header("Answer")
        st.subheader(result['answer'])
        st.caption("Sources")
        st.write(result['sources'])