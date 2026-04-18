from fastapi import FastAPI
from huggingface_hub import InferenceClient
from pydantic import BaseModel
import os

app = FastAPI()

# Initialize client
client = InferenceClient(
    token=os.getenv("HF_TOKEN"),   # Better to use environment variable
)

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
def chat(request: ChatRequest):
    response = client.chat_completion(
        model="meta-llama/Llama-3.3-70B-Instruct",
        messages=[{"role": "user", "content": request.message}],
        max_tokens=300,
        temperature=0.7
    )
    
    return {"reply": response.choices[0].message.content}

# Run this command in terminal:
# uvicorn app:app --reload