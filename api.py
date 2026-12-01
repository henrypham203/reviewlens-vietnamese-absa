"""ReviewLens API and browser demo. Run uvicorn api:app from the repo root."""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import server

app = FastAPI(title="ReviewLens", version="1.0")


class Review(BaseModel):
    review_id: str = Field(min_length=1)
    review: str = Field(min_length=1, max_length=10000)


class Batch(BaseModel):
    reviews: list[Review]


@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
def home():
    return FileResponse(server.ROOT / "web/index.html")


@app.get("/api/status")
def status():
    missing = server.missing()
    return {"available": not missing, "loaded": server._predictor is not None, "missing": missing}


@app.post("/api/predict")
def predict(batch: Batch):
    reviews = batch.reviews
    if not 1 <= len(reviews) <= 32:
        raise HTTPException(400, "Mỗi request cần 1–32 bình luận.")
    if len({r.review_id for r in reviews}) != len(reviews):
        raise HTTPException(400, "review_id bị trùng.")
    if any(not r.review.strip() for r in reviews):
        raise HTTPException(400, "Bình luận trống.")
    try:
        return {"results": server.infer([{"review_id": r.review_id, "review": r.review} for r in reviews])}
    except FileNotFoundError as err:
        raise HTTPException(503, str(err)) from err


from fastapi.staticfiles import StaticFiles
import lexical
app.mount("/assets", StaticFiles(directory=server.ROOT/"web/assets"), name="assets")

@app.get("/workbench", include_in_schema=False)
def workbench():
    return FileResponse(server.ROOT/"web/workbench.html")

@app.post("/api/predict-cpu")
def cpu_predict(batch: Batch):
    if not 1 <= len(batch.reviews) <= 32 or any(not r.review.strip() for r in batch.reviews):
        raise HTTPException(400, "Cần 1–32 bình luận có nội dung.")
    if len({r.review_id for r in batch.reviews}) != len(batch.reviews):
        raise HTTPException(400, "review_id bị trùng.")
    return {"results": [dict(**lexical.predict(r.review), review_id=r.review_id, review=r.review) for r in batch.reviews]}
