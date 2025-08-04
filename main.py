# main.py

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
import uuid
import os

from utils.whisper_model import transcribe_audio
from utils.gpt2_model import generate_response
from utils.tts_model import text_to_speech

app = FastAPI()

@app.post("/chat/")
async def chat(file: UploadFile = File(...)):
    try:
        # Step 1: Save uploaded audio file
        file_id = str(uuid.uuid4())
        input_path = f"input_{file_id}.wav"
        output_path = f"output_{file_id}.mp3"

        with open(input_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Step 2: Transcribe audio to text
        transcribed_text = transcribe_audio(input_path)

        # Step 3: Generate response text using GPT-2
        response_text = generate_response(transcribed_text)

        # Step 4: Convert response text to speech
        text_to_speech(response_text, output_path)

        # Step 5: Return the speech audio file
        return FileResponse(output_path, media_type="audio/mpeg", filename="response.mp3")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
