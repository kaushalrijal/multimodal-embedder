from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from PIL import Image
import io
import os

from transformers import BlipProcessor, BlipForConditionalGeneration
from sentence_transformers import SentenceTransformer

app = FastAPI()

# ---- Shared secret ----
EMBEDDING_SECRET = os.getenv("EMBEDDING_SECRET")

if not EMBEDDING_SECRET:
    raise RuntimeError("EMBEDDING_SECRET is not set")

# ---- Load models once ----
caption_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base",
    use_fast=True
)
caption_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

@app.get("/")
async def greet():
    return {"message": "Hello World"}

@app.post("/embed")
async def embed(
    image: UploadFile = File(None),
    text: str = "",
    x_embedding_secret: str | None = Header(default=None),
):
    # ---- AUTH CHECK ----
    if x_embedding_secret != EMBEDDING_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")

    caption = ""

    # ---- Image → Caption ----
    if image is not None:
        image_bytes = await image.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        inputs = caption_processor(images=img, return_tensors="pt")
        out = caption_model.generate(**inputs, max_new_tokens=50)
        caption = caption_processor.decode(out[0], skip_special_tokens=True)

    # ---- Combine text ----
    combined_text = text.strip()
    if caption:
        combined_text = f"{combined_text}\n\nImage description: {caption}".strip()

    if not combined_text:
        raise HTTPException(status_code=400, detail="No text or image provided")

    # ---- Text → Embedding ----
    embedding = embedding_model.encode(combined_text).tolist()

    return {
        "caption": caption,
        "embedding": embedding,
        "dim": len(embedding),
    }