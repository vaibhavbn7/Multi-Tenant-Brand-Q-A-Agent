from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Application startup
    print(f"{settings.app_name} is starting...")

    yield

    # Application shutdown
    print(f"{settings.app_name} is shutting down...")


app = FastAPI(
    title="Brand Q&A Agent",
    description=(
        "A multi-tenant RAG-based Brand Q&A API "
        "built using FastAPI, LangChain, LangGraph, "
        "Gemini, and ChromaDB."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routes
app.include_router(router)


@app.get("/")
async def root():
    return {
        "message": "Welcome to Brand Q&A Agent API",
        "docs": "/docs",
        "health": "/health",
    }