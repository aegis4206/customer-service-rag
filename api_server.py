from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import time

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# LLM測試用api token
from langchain_openai import ChatOpenAI


# 設定環境常數
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "customer-service"
PPLX_API_KEY = "pplx-sk-xxx"
# ===== 全域變數 =====
vector_store = None
retriever = None
llm = None
query_rewriter = None
rag_chain = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("智能客服啟動")
    initialize_rag_system()
    yield
    print("智能客服關閉")


app = FastAPI(title="智能客服 API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str
    use_rewrite: bool = True


class AnswerResponse(BaseModel):
    answer: str
    rewritten_question: str = None
    sources: list


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "customer-service"
    messages: List[Message]
    temperature: Optional[float] = 0.2
    max_tokens: Optional[int] = 2000
    stream: Optional[bool] = False


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]


def initialize_rag_system():
    global vector_store, retriever, llm, query_rewriter, rag_chain

    print(f"初始化 RAG 系統...")
    print(f"Ollama URL: {OLLAMA_BASE_URL}")

    embeddings = OllamaEmbeddings(model="bge-m3", base_url=OLLAMA_BASE_URL)

    if not os.path.exists(CHROMA_DB_PATH):
        raise RuntimeError("找不到向量資料庫，請先執行 rag_system.py 建立資料庫")

    vector_store = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )
    print(f"向量資料庫載入完成（{vector_store._collection.count()} 筆文檔）")

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 5,  # 返回結果數量
            "fetch_k": 20,  # MMR 初篩數量
            "lambda_mult": 0.5,  # MMR 多樣性參數
            "score_threshold": 0.5,  # 相似度門檻（0-1）
        },
    )

    # llm = OllamaLLM(
    #     model="granite3-dense:8b",
    #     base_url=OLLAMA_BASE_URL,
    #     temperature=0.2,
    #     num_thread=16
    # )

    # llm = OllamaLLM(
    # model="qwen3:8b",
    # base_url=OLLAMA_BASE_URL,
    # temperature=0.15,  # 降低隨機性
    # num_predict=1500,  # 縮短回答
    # num_thread=16,
    # top_p=0.9,
    # repeat_penalty=1.1
    # )

    # 測試用LLM
    llm = ChatOpenAI(
        model="sonar",
        temperature=0.2,
        max_tokens=2000,
        openai_api_key=PPLX_API_KEY,
        openai_api_base="https://api.perplexity.ai",
    )

    query_rewrite_prompt = ChatPromptTemplate.from_template(
        """
你是一個問題改寫專家。請將用戶的簡短問題改寫成更完整、更適合搜尋的問題。

規則：
- 如果問題已經完整，直接返回原問題
- 如果問題過於簡短，擴展相關關鍵字
- 保持問題的原意
- 使用繁體中文改寫

用戶問題：{question}

改寫後的問題："""
    )

    query_rewriter = query_rewrite_prompt | llm | StrOutputParser()

    answer_prompt = ChatPromptTemplate.from_template(
        """
你是專業客服助理。請根據知識庫中的資訊來回答用戶問題。

重要規則：
- 仔細理解用戶問題的核心意圖
- 回答要完整、準確、友善
- 如果知識庫中完全沒有相關資訊，請禮貌地告知「抱歉，這個問題我目前無法回答，建議您聯繫客服專線或官網客服」
- 可以適當使用分點、步驟來讓回答更清楚

知識庫內容：
{context}

用戶問題：{question}

客服回答：
"""
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {
            "context": query_rewriter | retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | answer_prompt
        | llm
        | StrOutputParser()
    )

    print("RAG 系統初始化完成！")


@app.get("/")
async def root():
    return {
        "message": "智能客服 API",
        "status": "running",
        "endpoints": {
            "openai_chat": "/v1/chat/completions (POST) - OpenAI 相容",
            "ask": "/api/ask (POST) - 原始端點",
            "health": "/health (GET)",
            "models": "/v1/models (GET)",
            "docs": "/docs",
        },
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "vector_store": "loaded" if vector_store is not None else "not loaded",
        "documents_count": vector_store._collection.count() if vector_store else 0,
        "ollama_url": OLLAMA_BASE_URL,
    }


# OpenAI 相容的 models 端點
@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "customer-service",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "white",
                "permission": [],
                "root": "customer-service",
                "parent": None,
            }
        ],
    }


# OpenAI 相容的 chat completions 端點
@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """
    OpenAI 相容的聊天完成端點
    可直接在 OpenUI 中使用
    """
    try:
        # 提取最後一條用戶訊息
        user_message = None
        for msg in reversed(request.messages):
            if msg.role == "user":
                user_message = msg.content
                break

        if not user_message:
            raise HTTPException(status_code=400, detail="找不到用戶訊息")

        # 使用 RAG 生成回答
        answer = rag_chain.invoke(user_message)

        # 構建 OpenAI 格式的回應
        response = {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(user_message.split()),
                "completion_tokens": len(answer.split()),
                "total_tokens": len(user_message.split()) + len(answer.split()),
            },
        }

        return response

    except Exception as e:
        print(f"處理 OpenAI 聊天完成請求時發生錯誤：{str(e)}")
        raise HTTPException(status_code=500, detail=f"處理請求時發生錯誤：{str(e)}")


@app.post("/api/ask", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    try:
        if not request.question.strip():
            raise HTTPException(status_code=400, detail="問題不能為空")

        rewritten_question = None
        if request.use_rewrite:
            rewritten_question = query_rewriter.invoke(request.question)
            search_query = rewritten_question
        else:
            search_query = request.question

        retrieved_docs = retriever.invoke(search_query)
        answer = rag_chain.invoke(request.question)

        sources = []
        for doc in retrieved_docs:
            sources.append(
                {
                    "category": doc.metadata.get("category", "未分類"),
                    "question": doc.metadata.get("question", ""),
                    "content": doc.page_content[:150] + "...",
                }
            )

        return AnswerResponse(
            answer=answer, rewritten_question=rewritten_question, sources=sources
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"處理問題時發生錯誤：{str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api_server:app", host="0.0.0.0", port=8888, log_level="info", reload=True
    )
