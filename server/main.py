from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline, Conversation

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # adjust for production
    allow_methods=["*"],
    allow_headers=["*"],
)

chatbot = pipeline("conversational", model="microsoft/DialoGPT-medium")

@app.post("/chat")
async def chat(message: str = Form(...)):
    conversation = Conversation(message)   # Wrap input message in Conversation object
    result = chatbot(conversation)         # Passing Conversation to pipeline
    response_text = result.generated_responses[-1]  # Get generated response from Conversation object
    return {"response": response_text}
