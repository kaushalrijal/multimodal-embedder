# Embeddings API

A FastAPI service that generates embeddings from text and images, built to power the [Kontext](https://github.com/kaushalrijal/kontext) project.

## What It Does

This API provides a `/embed` endpoint that:
- Accepts text and/or images
- Generates image captions using BLIP (if an image is provided)
- Combines the text and image caption
- Returns a 384-dimensional embedding vector using Sentence Transformers

The embeddings can be used for semantic search, similarity matching, and other ML applications.

## Models Used

- **Image Captioning**: Salesforce/blip-image-captioning-base
- **Text Embeddings**: sentence-transformers/all-MiniLM-L6-v2

## Installation

1. Clone the repository:
```bash
git clone <repo-url>
cd Embeddings
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up the environment variable:
```bash
export EMBEDDING_SECRET=""
```
Replace the empty string with your secret key.

## Running the Server

Start the API server:
```bash
uvicorn main:app --host 0.0.0.0 --port 8050
```

The API will be available at `http://0.0.0.0:8050` (or `http://127.0.0.1:8050` for local access)

## API Endpoints

### `GET /`
Health check endpoint.

**Response:**
```json
{
  "Message": "Hello World"
}
```

### `POST /embed`
Generate embeddings from text and/or image.

**Parameters:**
- `text` (optional): Text string to embed
- `image` (optional): Image file to process

**Response:**
```json
{
  "caption": "generated image caption",
  "embedding": [0.123, -0.456, ...],
  "dim": 384
}
```

## Example Usage

**With text only:**
```bash
curl -X POST "http://127.0.0.1:8050/embed" \
  -F "text=A beautiful sunset over the mountains"
```

**With image only:**
```bash
curl -X POST "http://127.0.0.1:8050/embed" \
  -F "image=@photo.jpg"
```

**With both text and image:**
```bash
curl -X POST "http://127.0.0.1:8050/embed" \
  -F "text=My vacation photo" \
  -F "image=@photo.jpg"
```

## Built For

This service was created to provide embedding generation capabilities for [Kontext](https://github.com/kaushalrijal/kontext), enabling semantic search and similarity matching for multimodal content.
