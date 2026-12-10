"""Pydantic schemas: validate every request before it reaches the model."""
from pydantic import BaseModel, ConfigDict, Field


class HouseFeatures(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "med_inc": 8.3252,
                "house_age": 41.0,
                "ave_rooms": 6.984,
                "ave_bedrms": 1.024,
                "population": 322.0,
                "ave_occup": 2.556,
                "latitude": 37.88,
                "longitude": -122.23,
            }
        },
    )

    med_inc: float = Field(..., gt=0, le=20, description="Median income in block group ($10,000s)")
    house_age: float = Field(..., ge=0, le=100, description="Median house age in years")
    ave_rooms: float = Field(..., gt=0, le=200, description="Average rooms per household")
    ave_bedrms: float = Field(..., gt=0, le=50, description="Average bedrooms per household")
    population: float = Field(..., ge=1, le=50_000, description="Block group population")
    ave_occup: float = Field(..., gt=0, le=1_500, description="Average household members")
    latitude: float = Field(..., ge=32.0, le=42.5, description="Latitude (California)")
    longitude: float = Field(..., ge=-124.5, le=-114.0, description="Longitude (California)")

    def to_row(self) -> list[float]:
        """Order must match the training columns of fetch_california_housing."""
        return [
            self.med_inc, self.house_age, self.ave_rooms, self.ave_bedrms,
            self.population, self.ave_occup, self.latitude, self.longitude,
        ]


class PredictionResponse(BaseModel):
    predicted_price: float = Field(..., description="Predicted median house value in USD")
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
