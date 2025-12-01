# RAG-PDF-Chat-Assistant-Local-LLM-ChromaDB-
This project implements a simple Retrieval-Augmented Generation (RAG) pipeline designed to answer questions based on the content of a local PDF document. It uses LangChain for orchestration, ChromaDB as the local vector store, and a small, performant Hugging Face Large Language Model (LLM) for generating answers.
The RAG process involves:Loading the PDF document.Splitting the text into smaller, manageable chunks.Embedding those chunks into dense vector representations.Storing the vectors in the Chroma vector database.Retrieving the most relevant chunks based on a user query.Generating a final answer by feeding the retrieved context and the query to the LLM.📄 Source DocumentDocument NamePurposerag_survey.pdfThe core document used for question-answering. All answers are grounded in the content of this PDF.📦 Python DependenciesThe following packages were installed in the (venv) virtual environment to run the project. These libraries are essential for building the RAG pipeline.Installation CommandBashpip install langchain langchain-community chromadb transformers accelerate sentence-transformers torch
Confirmed Core Packages (from pip list)PackageVersionRole in RAG Pipelinelangchain(Installed)Core framework, handles chains and prompts.langchain-community0.4.1Provides components like PyPDFLoader and Chroma.chromadb1.3.5The local Vector Database for storing and searching text embeddings.transformers4.57.3Used to load and utilize the Hugging Face LLM.accelerate1.12.0Enables efficient loading and running of the LLM.sentence-transformers5.1.2Provides the embedding model (all-MiniLM-L6-v2) to convert text to vectors.torch2.9.1The underlying deep learning library (PyTorch) required by the LLM and Embedding model.💻 Python Script: rag_assistant.pyThis script contains the full RAG pipeline implementation. Note: The heavy Mistral model has been replaced with the lighter Zephyr model to prevent system crashes.Pythonimport os
import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- 1. CONFIGURATION (Edit these values) ---
PDF_PATH = "rag_survey.pdf"
CHROMA_DB_PATH = "./chroma_db"

# Embedding Model (Converts text to vectors)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Large Language Model (Generates the final answer)
# Using a lighter 7B model (Zephyr) to prevent system crashes
LLM_MODEL_NAME = "HuggingFaceH4/zephyr-7b-beta" 
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.1 

# Document Processing Settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# --- 2. INITIALIZATION FUNCTIONS ---

def get_retriever():
    """Initializes embeddings and loads or creates the Chroma vector store."""
    print(f"Loading Embedding Model: {EMBEDDING_MODEL_NAME}...")
    
    # HuggingFaceEmbeddings model for text-to-vector conversion
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'} # Use 'cuda' if you have a working GPU
    )

    if os.path.exists(CHROMA_DB_PATH):
        print(f"Loading existing vector store from {CHROMA_DB_PATH}...")
        vectorstore = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings
        )
    else:
        print(f"Creating new vector store from {PDF_PATH}...")
        
        # Load the PDF
        loader = PyPDFLoader(PDF_PATH)
        documents = loader.load()
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        texts = text_splitter.split_documents(documents)
        print(f"Split {len(documents)} pages into {len(texts)} chunks.")

        # Create vector store and persist to disk
        vectorstore = Chroma.from_documents(
            documents=texts,
            embedding=embeddings,
            persist_directory=CHROMA_DB_PATH
        )
        print("Vector store creation complete.")

    return vectorstore.as_retriever()


def get_llm_pipeline():
    """Loads the Hugging Face LLM and returns it as a LangChain pipeline."""
    print(f"\nLoading LLM: {LLM_MODEL_NAME}...")
    
    # 1. Load Tokenizer and Model
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    
    # 2. Create the Hugging Face text-generation pipeline
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        do_sample=True,
        top_k=50,
        return_full_text=False,
    )
    
    print("LLM pipeline loaded successfully.")
    return pipe


def main():
    # --- 3. RAG PIPELINE SETUP ---
    retriever = get_retriever()
    llm_pipeline = get_llm_pipeline()

    # Define the custom prompt template
    prompt_template = """
    [INST] You are an expert RAG assistant. Use ONLY the following context to answer the question. 
    If you do not know the answer based on the context, state that you cannot find the answer.
    
    Context: {context}
    Question: {question} [/INST]
    Answer:
    """
    
    rag_prompt = PromptTemplate.from_template(prompt_template)
    
    # Create the RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm_pipeline,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
        chain_type_kwargs={"prompt": rag_prompt}
    )

    # --- 4. INTERACTIVE CHAT LOOP ---
    print("\n--- RAG Chat Assistant Ready ---")
    print("Ask a question about the PDF or type 'exit' to quit.")
    
    while True:
        question = input("\nYou: ")
        if question.lower() == 'exit':
            break
        
        try:
            # Invoke the RAG chain
            response = qa_chain.invoke(question)
            
            # Print the result
            print(f"Assistant: {response['result'].strip()}")

        except Exception as e:
            print(f"\nAn error occurred: {e}")
            break

if __name__ == "__main__":
    main()
