import os
import numpy
import tensorflow as tf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import keras

app = FastAPI()
app.add_middleware(
   CORSMiddleware,
   allow_origins=["*"],  # Дозволяє запити з будь-якого домену
   allow_credentials=True,
   allow_methods=["*"],  # Дозволяє будь-які HTTP методи (GET, POST, тощо)
   allow_headers=["*"],  # Дозволяє будь-які заголовки
)
model = keras.models.load_model("myModel.keras")


class MatrixRequest(BaseModel):
   matrix: List[List[int]]


@app.post("/process_matrix")
async def process_matrix(data: MatrixRequest):
   if os.path.isfile("./myModel.keras"):
       image = numpy.array(data.matrix).reshape(-1, 28, 28, 1)
       prediction = model.predict(image) #type: ignore
       class_prediction = numpy.argmax(prediction)
       return {"result": int(class_prediction)}
   return False
