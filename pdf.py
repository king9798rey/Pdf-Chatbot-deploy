from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import os
import tempfile

load_dotenv()
api_key= os.getenv("GROQ_API_KEY")


def pdfchatbot(uploaded_file):

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name


#loding
    loder=PyPDFLoader(file_path=tmp_path, extract_images=False)
    docs=loder.load()

    # Clean up temp file
    os.unlink(tmp_path)


#splitter
    splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks_list=splitter.split_documents(docs)



#embedding

    embedding= HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

#vector store

    vector_store = FAISS.from_documents(chunks_list, embedding)

#Retriver
    retriver=vector_store.as_retriever(search_type="similarity",
                search_kwargs={"k": 4})

#Agumantion
    prompt= PromptTemplate(
        template=""" You are a helpful PDF assistant.

                    Use the provided context to answer the user's question.

                    If the answer can be inferred from the document, provide your best answer.

                    If the information is not available in the document, say:
                    "I could not find this information in the uploaded PDF."

                    content:{context}
                    question:{question}
    """,
        input_variables=['context', 'question']
    )

#llm

    llm= ChatGroq(model="llama-3.1-8b-instant", temperature=0.4)

    parser=StrOutputParser()

    def format_docs(docs):
         return "\n\n".join(doc.page_content for doc in docs)


    chain=({
        'context': retriver| RunnableLambda(format_docs),
        'question': RunnablePassthrough()
    }| prompt | llm | parser
    )

    return chain







