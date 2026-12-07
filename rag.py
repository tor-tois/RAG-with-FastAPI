from dotenv import load_dotenv
import os
import shutil
import uuid
from fastapi import HTTPException, UploadFile
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

# Load environment variables from .env file
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"

# Initialize the LLM (created lazily if the key was missing at import time)
llm = (
    ChatGoogleGenerativeAI(api_key=GEMINI_API_KEY, model=LLM_MODEL, temperature=0.2)
    if GEMINI_API_KEY
    else None
)


def _get_llm():
    global llm
    if llm is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY is not configured. Set it in the .env file.",
            )
        llm = ChatGoogleGenerativeAI(api_key=api_key, model=LLM_MODEL, temperature=0.2)
    return llm


def _get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL, google_api_key=GEMINI_API_KEY
    )


upload_folder = "data"
upload_vector = "vectorstore"

# Retriever of the most recently uploaded document (used when no
# document_id is given). None until the first successful upload.
retriever = None

# Cache of retrievers by document_id, so any previously uploaded
# document can be queried, not just the latest one.
retrievers = {}

os.makedirs(upload_folder, exist_ok=True)
os.makedirs(upload_vector, exist_ok=True)


def _validate_document_id(document_id: str) -> str:
    """Normalize/check a document_id so it cannot be used for path traversal."""
    try:
        return str(uuid.UUID(str(document_id)))
    except (ValueError, AttributeError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid document_id format.")


def get_retriever(document_id: str | None = None):
    """Return the retriever for document_id, or the latest upload's retriever."""
    global retriever

    if document_id:
        normalized_id = _validate_document_id(document_id)

        if normalized_id in retrievers:
            return retrievers[normalized_id]

        vectorstore_path = os.path.join(upload_vector, normalized_id)
        if not os.path.isdir(vectorstore_path):
            raise HTTPException(
                status_code=404,
                detail=f"No document found with document_id '{normalized_id}'.",
            )

        # Only ever loads indexes this app created itself under vectorstore/.
        db = FAISS.load_local(
            vectorstore_path,
            _get_embeddings(),
            allow_dangerous_deserialization=True,
        )
        loaded_retriever = db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5},
        )
        retrievers[normalized_id] = loaded_retriever
        return loaded_retriever

    if retriever is None:
        raise HTTPException(
            status_code=400,
            detail="Upload a PDF before submitting a query.",
        )
    return retriever


# Function to load and process the PDF document
async def setup_rag(file: UploadFile):
    # Check filename extension
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Only PDF files are allowed.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    document_id = str(uuid.uuid4())
    file_path = os.path.join(upload_folder, f"{document_id}.pdf")
    vectorstore_path = os.path.join(upload_vector, document_id)

    # Save the uploaded file
    with open(file_path, "wb") as buffer:
        buffer.write(content)

    try:
        # Load the PDF document
        pdf_loader = PyMuPDFLoader(file_path)
        documents = pdf_loader.load()

        if not documents or not any(doc.page_content.strip() for doc in documents):
            raise HTTPException(
                status_code=400,
                detail="The uploaded PDF is empty or contains no readable text.",
            )

        # Split documents into chunks
        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " ", "."],
            chunk_size=1000,
            chunk_overlap=50,
        )
        document_chunks = splitter.split_documents(documents)

        if not document_chunks:
            raise HTTPException(
                status_code=400,
                detail="The uploaded PDF contains no readable text.",
            )

        # Create embeddings and the vector store from the document chunks
        db = FAISS.from_documents(
            documents=document_chunks,
            embedding=_get_embeddings(),
        )
        db.save_local(vectorstore_path)

        document_retriever = db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5},
        )

        global retriever
        retriever = document_retriever
        retrievers[document_id] = document_retriever

        return document_id, file.filename, len(documents), len(document_chunks)

    except HTTPException:
        # Clean up the saved file/index of a rejected PDF, then keep the
        # original status code (400) instead of turning it into a 500.
        if os.path.exists(file_path):
            os.remove(file_path)
        shutil.rmtree(vectorstore_path, ignore_errors=True)
        raise
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        shutil.rmtree(vectorstore_path, ignore_errors=True)
        raise HTTPException(
            status_code=500, detail=f"Error occurred while processing the PDF: {str(e)}"
        )


async def rag_response(query: str, document_id: str | None = None):
    if not query or not query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    active_retriever = get_retriever(document_id)

    # Retrieve the relevant documents
    retriever_docs = await active_retriever.ainvoke(query)

    # Prepare the context for the LLM. Combine the query with the retrieved context
    context = "\n".join([doc.page_content for doc in retriever_docs])

    if not context.strip():
        return "I don't know."

    # Create a prompt for the LLM using the retrieved context and the user's query
    prompt = f"""
    Answer the question using only the following context.

    Context:
    {context}

    Question:
    {query}

    If the answer is not available in the context,
    say "I don't know."
    """

    # Generate a response using the LLM
    response = await _get_llm().ainvoke(prompt)
    content = response.content
    return content if isinstance(content, str) else str(content)
