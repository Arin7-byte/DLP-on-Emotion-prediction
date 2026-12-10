from contextlib import asynccontextmanager
from fastapi import FastAPI ,HTTPException
from fastapi.staticfiles import StaticFiles
import re
from pydantic import BaseModel ,Field
from keras.models import load_model
import pickle
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
import numpy as np


model_path = "BiGRU_model.keras"
tokenizer_path = "tokenizer.pkl"

max_sequence_length = 50

emotion_lables=['sadness','joy','love','anger','fear','suprise']
EMOTION_EMOJIS = {
    "sadness":"😢",
    "joy":"😊",
    "love":"❤️",
    "anger":"😠",
    "fear":"😨",
    "suprise":"😮",
}

#preprocess the upcoming ,cleans raw text so it matches the format used while training
def preprocess_text(text:str)->str:
    text=text.lower()
    text=re.sub(r"'","",text)
    text=re.sub(r"[^a-z0-9\s]"," ",text)
    text=re.sub(r"\s"," ",text).strip()
    return text

#request and response schemes
#input
class TextInput(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="the sentence to analyze",
        json_schema_extra={"examples": ["i feel so happy and excited"]}
    )

class PredictionResponse(BaseModel):
    text: str
    predicted_emotion: str
    confidence: float
    all_probabilities: dict[str, float]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

#model loadingand lifespan
#load the model and tokenizer once server start up
dl_model={} #if both bigru ,tokenixzer-true,if one of them is thier then false

@asynccontextmanager
async def lifespan(app:FastAPI):
    print('loading the model and tokenizer...')
    dl_model["BiGRU"]=load_model(model_path) 
    with open(tokenizer_path,'rb')as file:
        dl_model["Tokenizer"]=pickle.load(file)
        print('model loaded successfully...')

        yield #pause, model is loaded and server is running and at this point model wait 
        dl_model.clear()# server closes and new server loads

        #mount the static files to fastapi app
        #1 enable cors(cross origin resource sharing)to allow request from diff. origin
app = FastAPI(
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=['*'],
)

app.mount('/static',StaticFiles(directory="static"),name="static")

# Api endpoints 
# A. server ui homepage('/')

@app.get('/',include_in_schema=False)
def server_ui():
    return  FileResponse('static/index.html')

# B. health check endponit('health')
@app.get('/health',response_model = HealthResponse )
def health_check():
    return HealthResponse(status="server is running",model_loaded=bool(dl_model))

# c. predict emotion endpoint('/predict')
# Predict emotion for the given input text
@app.post('/predict', response_model = PredictionResponse)
def predict_emotion(text_input: TextInput):
    # Fetch the loaded model and tokenizer from the shared dict
    BiGRU_model = dl_model.get("BiGRU")
    tokenizer_model = dl_model.get("Tokenizer")

    # Guard against calls made before startup finishes loading them
    if BiGRU_model is None or tokenizer_model is None:
        raise HTTPException(status_code=503, detail="model is not loaded yet. please try again later")

    # 1. Clean the raw input text the same way training data was cleaned
    cleaned_text = preprocess_text(text_input.text)

    # 2. Convert cleaned text into token IDs using the saved tokenizer
    tokenized_text = tokenizer_model.texts_to_sequences([cleaned_text])

    # 3. Pad/truncate to the fixed length the model expects
    padded_sequence = pad_sequences(
        tokenized_text,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post",
    )

    # 4. Run inference — get probability for each emotion class
    probabilities = BiGRU_model.predict(padded_sequence)[0]

    # 5. Pick the highest-probability class as the predicted emotion
    top_emotion_index = int(np.argmax(probabilities))

    # 6. Build a label -> probability mapping for the full response
    all_probabilities = {
        label: float(prob) for prob, label in zip(probabilities, emotion_lables)
    }

    # 7. Return the structured response matching PredictionResponse
    return PredictionResponse(
        text=text_input.text,
        predicted_emotion=emotion_lables[top_emotion_index],
        confidence=float(probabilities[top_emotion_index]),
        all_probabilities=all_probabilities
    )
