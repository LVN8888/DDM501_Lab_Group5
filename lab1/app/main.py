"""
FastAPI application for Movie Rating Prediction.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import logging

from app.config import API_TITLE, API_DESCRIPTION, API_VERSION, MODEL_VERSION
from app.model import MovieRatingModel
from app.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# Initialize FastAPI app
# =============================================================================
app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# Load model at startup
# =============================================================================
model: MovieRatingModel = None


@app.on_event("startup")
async def startup_event():
    """Load model when application starts."""
    global model
    try:
        model = MovieRatingModel()
        logger.info("Model loaded successfully at startup")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        # Model will be None, health check will report unhealthy


# =============================================================================
# Health Check Endpoint (PROVIDED - DO NOT MODIFY)
# =============================================================================
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Returns the health status of the API and whether the model is loaded.
    """
    return HealthResponse(
        status="healthy" if model and model.is_loaded() else "unhealthy",
        model_loaded=model is not None and model.is_loaded()
    )


# =============================================================================
# Prediction Endpoints
# =============================================================================
PREDICTION_ERRORS = {
    500: {
        "description": "Prediction failed",
        "content": {"application/json": {"example": {"detail": "Reason for the failure"}}},
    },
    503: {
        "description": "Model not loaded",
        "content": {"application/json": {"example": {"detail": "Model not loaded"}}},
    },
}


def get_loaded_model() -> MovieRatingModel:
    """Return the loaded model, or answer 503 if it is not available."""
    if model is None or not model.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    return model


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses=PREDICTION_ERRORS,
    tags=["Prediction"],
)
async def predict(request: PredictionRequest):
    """
    Predict the rating a user would give to a movie.

    An unknown user or movie still gets a rating, estimated from the averages
    the model learned.
    """
    loaded_model = get_loaded_model()
    try:
        return PredictionResponse(
            user_id=request.user_id,
            movie_id=request.movie_id,
            predicted_rating=loaded_model.predict(request.user_id, request.movie_id),
            model_version=MODEL_VERSION,
        )
    except Exception as e:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    responses=PREDICTION_ERRORS,
    tags=["Prediction"],
)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict ratings for several user-movie pairs in one request.

    Results come back in the same order as the request. An empty list returns
    an empty result.
    """
    loaded_model = get_loaded_model()
    try:
        ratings = loaded_model.predict_batch(
            [(item.user_id, item.movie_id) for item in request.predictions]
        )
        results = [
            PredictionResponse(
                user_id=item.user_id,
                movie_id=item.movie_id,
                predicted_rating=rating,
                model_version=MODEL_VERSION,
            )
            for item, rating in zip(request.predictions, ratings)
        ]
        return BatchPredictionResponse(predictions=results, total_count=len(results))
    except Exception as e:
        logger.exception("Batch prediction error")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Root endpoint
# =============================================================================
@app.get(
    "/",
    responses={200: {"content": {"application/json": {"example": {
        "name": API_TITLE,
        "version": API_VERSION,
        "description": API_DESCRIPTION,
        "docs": "/docs",
        "health": "/health",
    }}}}},
    tags=["Info"],
)
async def root():
    """Return the API name, version and links to the docs and health check."""
    return {
        "name": API_TITLE,
        "version": API_VERSION,
        "description": API_DESCRIPTION,
        "docs": "/docs",
        "health": "/health",
    }


# =============================================================================
# Model info endpoint
# =============================================================================
@app.get(
    "/model/info",
    responses={200: {"content": {"application/json": {"example": {
        "model_version": MODEL_VERSION,
        "model_type": "SVD (Collaborative Filtering)",
        "is_loaded": True,
    }}}}},
    tags=["Info"],
)
async def model_info():
    """Return the model version, its type and whether it is loaded."""
    return {
        "model_version": MODEL_VERSION,
        "model_type": "SVD (Collaborative Filtering)",
        "is_loaded": model is not None and model.is_loaded(),
    }


# =============================================================================
# Run with uvicorn (for development)
# =============================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
