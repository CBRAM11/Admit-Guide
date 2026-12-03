"""FastAPI service: JSON endpoints, Prometheus metrics, and the Gradio UI mounted at ``/``.

Run with ``uv run admit-guide`` (or ``uvicorn admit_guide.api:app``).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage pings

import gradio as gr  # noqa: E402
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, model_validator

from admit_guide import __version__
from admit_guide.features import FIELDS
from admit_guide.metrics import ERRORS, LATENCY, PREDICTED_PROB, REQUESTS
from admit_guide.service import Profile, as_records, get_service


class ProfileIn(BaseModel):
    gre: int = Field(315, ge=260, le=340, description="GRE total (verbal + quant)")
    gpa: float = Field(3.5, ge=0, le=4.0, description="Undergraduate GPA on a 4.0 scale")
    field: str = Field("Computer Science", description=f"One of: {', '.join(FIELDS)}")
    is_international: bool = False
    toefl: float | None = Field(None, ge=0, le=120)
    ielts: float | None = Field(None, ge=0, le=9)
    research_pubs: int = Field(0, ge=0, le=20)
    research_months: int = Field(0, ge=0, le=120)
    work_years: float = Field(0, ge=0, le=40)
    sop_strength: int = Field(3, ge=1, le=5, description="Self-rated, 1 (weak) to 5 (excellent)")
    lor_strength: int = Field(3, ge=1, le=5, description="Self-rated, 1 (weak) to 5 (excellent)")
    undergrad_tier: int = Field(3, ge=1, le=5, description="1 (least) to 5 (most selective)")

    @model_validator(mode="after")
    def check(self):
        if self.field not in FIELDS:
            raise ValueError(f"field must be one of: {', '.join(FIELDS)}")
        if self.is_international and self.toefl is None and self.ielts is None:
            raise ValueError("international applicants need a TOEFL or IELTS score")
        return self

    def to_profile(self) -> Profile:
        return Profile(**self.model_dump())


class PredictIn(BaseModel):
    profile: ProfileIn
    unitid: int


class RecommendIn(BaseModel):
    profile: ProfileIn
    states: list[str] | None = None
    control: str | None = Field(None, pattern="^(Public|Private nonprofit)$")
    max_tuition: float | None = Field(None, ge=0)


class ProgramsIn(BaseModel):
    query: str = Field(..., min_length=2, max_length=200)
    profile: ProfileIn | None = None
    top: int = Field(20, ge=1, le=100)


def create_app() -> FastAPI:
    api = FastAPI(
        title="Admit-Guide API",
        version=__version__,
        description="Graduate admission chances for 270 US research universities. "
        "Trained on simulated applicants; not a guarantee of admission.",
    )

    @api.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @api.middleware("http")
    async def track(request: Request, call_next: Callable):
        path = request.url.path
        if not path.startswith("/api"):
            return await call_next(request)
        start = time.perf_counter()
        response = await call_next(request)
        LATENCY.labels(path).observe(time.perf_counter() - start)
        REQUESTS.labels(path, str(response.status_code)).inc()
        return response

    def guarded(fn: Callable, endpoint: str):
        try:
            return fn()
        except (ValueError, KeyError) as exc:
            ERRORS.labels(endpoint).inc()
            raise HTTPException(status_code=422, detail=str(exc).strip("'")) from exc

    @api.get("/api/health")
    def health():
        service = get_service()
        return {"status": "ok", "version": __version__, "universities": len(service.universities)}

    @api.get("/api/universities")
    def universities():
        return [{"name": name, "unitid": int(uid)} for name, uid in get_service().school_options()]

    @api.post("/api/predict")
    def predict(body: PredictIn):
        result = guarded(
            lambda: get_service().predict(body.profile.to_profile(), body.unitid), "predict"
        )
        PREDICTED_PROB.observe(result["admit_probability"])
        return result

    @api.post("/api/recommend")
    def recommend(body: RecommendIn):
        df = guarded(
            lambda: get_service().recommend(
                body.profile.to_profile(), body.states, body.control, body.max_tuition
            ),
            "recommend",
        )
        return {"count": len(df), "schools": as_records(df)}

    @api.post("/api/programs")
    def programs(body: ProgramsIn):
        profile = body.profile.to_profile() if body.profile else None
        df = guarded(
            lambda: get_service().search_programs(body.query, profile, body.top), "programs"
        )
        return {"count": len(df), "results": as_records(df)}

    from admit_guide.ui import build_ui

    return gr.mount_gradio_app(api, build_ui(), path="/")


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(
        "admit_guide.api:app",
        host=os.environ.get("ADMIT_GUIDE_HOST", "0.0.0.0"),
        port=int(os.environ.get("ADMIT_GUIDE_PORT", 7860)),
    )


if __name__ == "__main__":
    main()
