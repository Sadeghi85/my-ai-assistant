import os
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from openai import AsyncOpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

app = FastAPI()

# Initialize OpenAI Client but point it to DeepSeek
client = AsyncOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com"
)


# Define the expected format of incoming requests from the frontend
class ChatRequest(BaseModel):
    context: str
    question: str


# API Endpoint to handle the AI generation
@app.post("/api/ask")
async def ask_deepseek(req: ChatRequest):
    if not req.question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        # Construct the system and user messages
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant. Use the provided context to answer the user's question accurately.",
            },
            {
                "role": "user",
                "content": f"Context:\n{req.context}\n\nQuestion:\n{req.question}",
            },
        ]

        # Call DeepSeek using the OpenAI SDK
        response = await client.chat.completions.create(
            model="deepseek-chat", messages=messages, temperature=0.7  # type: ignore
        )

        # Return the generated text
        return {"answer": response.choices[0].message.content}

    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Mount static files (this serves the frontend)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_home():
    return FileResponse("static/index.html")


# Run the server directly from Python
if __name__ == "__main__":
    print("Starting server at http://127.0.0.1:8000")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
