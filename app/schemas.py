from pydantic import BaseModel, Field


class HouseInput(BaseModel):

    median_income: float = Field(gt=0)

    house_age: float = Field(ge=0)

    average_rooms: float = Field(gt=0)

    average_bedrooms: float = Field(gt=0)

    population: float = Field(gt=0)

    average_occupancy: float = Field(gt=0)

    latitude: float = Field(ge=-90, le=90)

    longitude: float = Field(ge=-180, le=180)


class PredictionResponse(BaseModel):

    predicted_price: float