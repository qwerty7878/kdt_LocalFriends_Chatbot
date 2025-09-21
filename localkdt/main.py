from fastapi import FastAPI, Query
import requests, json
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from openai import OpenAI
import redis

app = FastAPI()

# -----------------------
# OpenAI 클라이언트
# -----------------------
client = OpenAI(api_key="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")

# -----------------------
# Redis 연결
# -----------------------
r = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)

# -----------------------
# Reranker 모델 로드 (로컬)
# -----------------------
model_name = "BAAI/bge-reranker-large"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

# -----------------------
# 김해시 API 호출
# -----------------------
def get_places(api_url: str):
    res = requests.get(api_url)
    data = res.json()
    return data.get("results", [])

# -----------------------
# Reranker
# -----------------------
def rerank(query: str, docs: list):
    pairs = [[query, d.get("name", "") + " " + d.get("address", "")] for d in docs]

    inputs = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        return_tensors="pt",
        max_length=512
    )
    with torch.no_grad():
        scores = model(**inputs).logits.squeeze(-1)

    scored_docs = []
    for doc, score in zip(docs, scores):
        scored_docs.append({**doc, "score": float(score)})

    scored_docs.sort(key=lambda x: x["score"], reverse=True)
    return scored_docs

# -----------------------
# GPT 호출
# -----------------------
def ask_gpt(query: str, context_docs: list):
    context = "\n".join(
        [f"{d.get('name')} - {d.get('address')}" for d in context_docs]
    )
    prompt = f"""너는 김해 관광 안내 챗봇이야.
사용자 질문: {query}

아래는 참고할 컨텍스트야:
{context}

위 내용을 참고해서 사용자 질문에 맞는 답변을 해줘.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

# -----------------------
# FastAPI 엔드포인트
# -----------------------
@app.get("/chat")
def chat(
    query: str = Query(..., description="사용자 질문"),
    category: str = Query("tourist", description="tourist|festival|restaurant"),
    limit: int = Query(3, description="가져올 개수")
):
    urls = {
        "tourist": "http://www.gimhae.go.kr/openapi/tour/tourinfo.do",
        "festival": "http://www.gimhae.go.kr/openapi/tour/festival.do",
        "restaurant": "http://www.gimhae.go.kr/openapi/tour/restaurant.do"
    }

    if category not in urls:
        return {"error": "invalid category"}

    # -----------------------
    # 캐시 확인
    # -----------------------
    cache_key = f"{category}:{query}:{limit}"
    cached = r.get(cache_key)
    if cached:
        return json.loads(cached)

    # -----------------------
    # 1) 김해 API에서 데이터 가져오기
    # -----------------------
    docs = get_places(urls[category])
    if not docs:
        return {"error": "no documents found"}

    # 2) Reranker로 정렬
    reranked = rerank(query, docs)

    # 3) Top-k 추출
    top_docs = reranked[:limit]

    # 4) GPT 호출
    answer = ask_gpt(query, top_docs)

    result = {
        "query": query,
        "category": category,
        "results": top_docs,
        "answer": answer
    }

    # -----------------------
    # Redis 캐싱 (TTL 3600초 = 1시간)
    # -----------------------
    r.setex(cache_key, 3600, json.dumps(result, ensure_ascii=False))

    return result
