from pydantic import BaseModel


class RatiosRequest(BaseModel):
    ratios: dict[str, float]
