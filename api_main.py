import os

import anyio
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Any, Dict, Literal, Optional

load_dotenv()

from rag_answer import rag_answer


class RagAnswerRequest(BaseModel):
    query: str = Field(min_length=1)
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "dense"
    top_k_search: int = Field(default=10, ge=1, le=50)
    top_k_select: int = Field(default=3, ge=1, le=20)
    use_rerank: bool = False
    query_transform: Optional[Literal["expansion", "decomposition", "hyde"]] = None
    verbose: bool = False


app = FastAPI(title="RAG Lab API", version="0.1.0")

allowed_origins = os.getenv("CORS_ALLOW_ORIGINS", "http://localhost:3000").split(",")
allowed_origins = [o.strip() for o in allowed_origins if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"] ,
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/rag/answer")
async def rag_answer_api(req: RagAnswerRequest) -> Dict[str, Any]:
    if req.top_k_select > req.top_k_search:
        raise HTTPException(status_code=400, detail="top_k_select phải <= top_k_search")

    try:
        def _run() -> Dict[str, Any]:
            return rag_answer(
                req.query,
                retrieval_mode=req.retrieval_mode,
                top_k_search=req.top_k_search,
                top_k_select=req.top_k_select,
                use_rerank=req.use_rerank,
                query_transform=req.query_transform,
                verbose=req.verbose,
            )

        result = await anyio.to_thread.run_sync(_run)
        return result
    except EnvironmentError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG error: {e}")
