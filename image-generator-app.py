from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from huggingface_hub import InferenceClient
from pydantic import BaseModel
import os
from PIL import Image
import io
from dotenv import load_dotenv

load_dotenv()   # Load .env file

app = FastAPI(title="FLUX Image Generator")

# Initialize client
client = InferenceClient(
    token=os.getenv("HF_TOKEN"),   # Better to use environment variable
    # token="hf_your_token_here"   # For quick testing
)

class ImageRequest(BaseModel):
    prompt: str
    width: int = 1024
    height: int = 1024
    steps: int = 4          # FLUX schnell works best with 4 steps

@app.post("/generate-image")
async def generate_image(request: ImageRequest):
    try:
        # Generate image using FLUX.1-schnell
        image = client.text_to_image(
            model="black-forest-labs/FLUX.1-schnell",
            prompt=request.prompt,
            width=request.width,
            height=request.height,
            num_inference_steps=request.steps,
            guidance_scale=0.0   # Recommended for FLUX schnell
        )
        
        # Save image temporarily
        image_path = "generated_image.png"
        image.save(image_path)
        
        return FileResponse(image_path, media_type="image/png", filename="flux_image.png")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating image: {str(e)}")

# Optional: Simple health check
@app.get("/")
async def root():
    return {"message": "FLUX Image Generator API is running! 🚀"}