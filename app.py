from dotenv import load_dotenv
import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAI
from langchain.chains import RetrievalQA
import asyncio
import threading
import os



def main():

    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)



    load_dotenv()
    st.set_page_config(page_title="PDF Reader", page_icon="📑")
    st.title("Ask Your PDF 📑")

    #upload PDF file
    pdf = st.file_uploader("Upload your PDF file", type="pdf")


    #extract text from PDF
    if pdf is not None:
        pdf_reader = PdfReader(pdf)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        #split text into chunks
        text_splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=1000, 
            chunk_overlap=200,
        )
        chunks = text_splitter.split_text(text)

        # Load Google Gemini API key
        google_api_key = os.getenv("GOOGLE_API_KEY")
        if not google_api_key:
            st.error("GOOGLE_API_KEY not found in environment variables.")
            return


        # Fix missing event loop in Streamlit
        
        

        #Create embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=google_api_key
        )
        knowledge_base = FAISS.from_texts(chunks, embeddings)

        #user input
        user_question = st.text_input("Ask Your Questions from your PDF: ")
        print(user_question)


        if user_question:
            docs = knowledge_base.similarity_search(user_question)
            
            # st.write(docs) #just docs output

            llm = GoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=google_api_key)
            qa = RetrievalQA.from_chain_type(
                llm=llm,
                retriever=knowledge_base.as_retriever(),
                chain_type="stuff",
            )

            response = qa.run(user_question)
            print(response)


            st.write(response)


if __name__ == "__main__":
    main()