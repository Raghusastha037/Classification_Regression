from fastapi import FastAPI
from app.views import router

app = FastAPI(
    title="AutoML API",
    description="AutoML with optional hyperparameter tuning & manual model selection",
    version="4.0"
)

app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
