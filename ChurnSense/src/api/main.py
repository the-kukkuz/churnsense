"""ChurnSense FastAPI main application."""

from fastapi import FastAPI

app = FastAPI(
    title="ChurnSense API",
    description="Customer churn prediction and model monitoring system",
    version="0.1.0",
)


@app.get("/", tags=["root"])
async def root():
    """Root endpoint returning API status."""
    return {"message": "ChurnSense API is running", "version": "0.1.0"}


@app.get("/health", tags=["health"])
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}