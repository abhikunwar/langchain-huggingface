import langchain
from langchain.document_loaders import PyPDFLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain_groq import ChatGroq
from langchain.vectorstores import FAISS
from dotenv import load_dotenv
import os

# load the model
load_dotenv()
groq_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(model_name="llama-3.3-70b-versatile",temperature=0.7,api_key=groq_key)

# load the pdf document
document = PyPDFLoader(file_path=r"C:/Users/DELL/Desktop/experience-letter-cybage.pdf")
pages = document.load()
# chunking
splitter = CharacterTextSplitter(chunk_size=50, chunk_overlap=10)
docs = splitter.split_documents(pages)
# test1
print(docs)


embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embedding_model)
query = "What is the main topic of the document?"
query_embedding = embedding_model.embed_query(query)
similar_docs = vectorstore.similarity_search_by_vector(query_embedding, k=3)

print(similar_docs)