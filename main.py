from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io

from transformers import BlipProcessor, BlipForConditionalGeneration
from sentence_transformers import SentenceTransformer

app = FastAPI()

# ---- Load models once ----
caption_processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base",
    use_fast=True
)
caption_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

@app.get("/")
async def greet():
    return {"Message": "Hello World"}

@app.post("/embed")
async def embed(
    image: UploadFile = File(None),
    text: str = ""
):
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
        return {"error": "No text or image provided"}

    # ---- Text → Embedding ----
    embedding = embedding_model.encode(combined_text).tolist()

    return {
        "caption": caption,
        "embedding": embedding,
        "dim": len(embedding)
    }