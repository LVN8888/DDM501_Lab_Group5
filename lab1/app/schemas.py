"""
Pydantic schemas for request/response validation.

Descriptions and examples declared here are what Swagger shows at /docs.
"""

from typing import List

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """A user-movie pair to predict a rating for."""

    user_id: str = Field(
        ..., min_length=1, description="User ID in MovieLens 100K", examples=["196"]
    )
    movie_id: str = Field(
        ..., min_length=1, description="Movie ID in MovieLens 100K", examples=["242"]
    )


class PredictionResponse(BaseModel):
    """Predicted rating for a user-movie pair."""

    # Pydantic reserves the "model_" prefix and warns about model_version without this
    model_config = ConfigDict(protected_namespaces=())

    user_id: str = Field(..., description="User ID from the request", examples=["196"])
    movie_id: str = Field(..., description="Movie ID from the request", examples=["242"])
    predicted_rating: float = Field(
        ..., description="Predicted rating, from 1.0 to 5.0", examples=[3.85]
    )
    model_version: str = Field(
        ..., description="Version of the model that made the prediction", examples=["1.0.0"]
    )


class HealthResponse(BaseModel):
    """Health status of the API."""

    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(..., description="'healthy' or 'unhealthy'", examples=["healthy"])
    model_loaded: bool = Field(
        ..., description="Whether the model is loaded and ready", examples=[True]
    )


class PredictionItem(PredictionRequest):
    """Single user-movie pair in a batch request."""


class BatchPredictionRequest(BaseModel):
    """List of user-movie pairs to predict ratings for."""

    predictions: List[PredictionItem] = Field(..., description="Pairs to predict, in order")


class BatchPredictionResponse(BaseModel):
    """Predicted ratings, in the same order as the request."""

    predictions: List[PredictionResponse] = Field(..., description="One result per pair")
    total_count: int = Field(..., description="Number of results", examples=[1])
