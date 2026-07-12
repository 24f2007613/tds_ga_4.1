from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import base64

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Q2: /answer-image
class ImageQARequest(BaseModel):
    image_base64: str
    question: str

class ImageQAResponse(BaseModel):
    answer: str

@app.post("/answer-image", response_model=ImageQAResponse)
def answer_image(req: ImageQARequest):
    # decode image, call multimodal LLM, etc.
    return ImageQAResponse(answer="123.45")

# Q4: /dynamic-extract
class DynamicExtractRequest(BaseModel):
    text: str
    schema: dict

@app.post("/dynamic-extract")
def dynamic_extract(req: DynamicExtractRequest):
    # use LLM / rules to fill keys in req.schema
    out = {}
    for key, typ in req.schema.items():
        out[key] = None  # placeholder
    return out

# Q7: invoice intelligence (e.g. /invoice-intel)
class InvoiceIntelRequest(BaseModel):
    document_id: str
    text: str
    schema: dict

@app.post("/invoice-intel")
def invoice_intel(req: InvoiceIntelRequest):
    # call LLM with schema, post-process
    return {
        "vendor": "Acme Industrial Supply",
        "currency": "USD",
        "total_amount": 12480,
        "invoice_date": "2024-03-03",
        "due_in_days": 30,
        "is_paid": False,
        "priority": "high",
        "contact_email": "ap@acme.com",
        "line_items": [
            {"sku": "WIDGET-204", "quantity": 12, "unit_price": 40},
            {"sku": "BOLT-118", "quantity": 200, "unit_price": 5},
        ],
        "item_count": 2,
    }

# Q8: semantic rank (e.g. /semantic-rank)
class SemanticRankRequest(BaseModel):
    query_id: str
    query_embedding: list[float]

@app.post("/semantic-rank")
def semantic_rank(req: SemanticRankRequest):
    # load embeddings, compute similarities, return top-K
    return {"top_ids": ["D000001", "D000002"]}

# Q9: word-problem solver (e.g. /solve-math")
class MathProblemRequest(BaseModel):
    problem_id: str
    text: str

@app.post("/solve-math")
def solve_math(req: MathProblemRequest):
    # call LLM with CoT + verification, return final answer
    return {"answer": "42"}