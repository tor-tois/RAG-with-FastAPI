from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from rag import rag_response, setup_rag
from model import Question_Metadata, Answer, QueryRequest

router = APIRouter()


@router.post("/upload/", response_model=Question_Metadata)
async def upload_file(file: UploadFile = File(...)) -> Question_Metadata:
    try:
        document_id, filename, total_pages, total_chunks = await setup_rag(file)
        return Question_Metadata(
            message="File uploaded successfully.",
            document_id=document_id,
            filename=filename,
            total_pages=total_pages,
            total_chunks=total_chunks,
        )
    except HTTPException:
        # Keep the original status code (e.g. 400 for an invalid/empty PDF)
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {str(e)}")


@router.get("/query/", response_model=Answer)
async def query_rag(
    query: str = Query(..., min_length=1),
    document_id: str | None = Query(default=None),
) -> Answer:
    try:
        response = await rag_response(query, document_id=document_id)
        return Answer(answer=response, document_id=document_id)
    except HTTPException:
        # Keep the original status code (e.g. 400 before upload, 404 for
        # an unknown document_id) instead of turning it into a 500.
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query/", response_model=Answer)
async def query_rag_post(payload: QueryRequest) -> Answer:
    try:
        response = await rag_response(payload.query, document_id=payload.document_id)
        return Answer(answer=response, document_id=payload.document_id)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
