from fastapi import FastAPI

from src.api.routes import router


app = FastAPI(
    title="Emotion Recognition API"
)

app.include_router(router)