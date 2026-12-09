from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from .backends import BackendError  # noqa: E402
from .engine import DATA, Band  # noqa: E402

log = logging.getLogger("overdub")
ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Overdub")
band = Band()
_leader = None
MAX_UPLOAD = 25 * 1024 * 1024  # a 16-bar stereo WAV at 40 BPM is ~17 MB


def _with_meta(state: dict) -> dict:
    """Attach llm provider info for the UI; keep engine's chat.ok."""
    from .llm import settings
    cfg = settings()
    chat = dict(state.get("chat") or {})
    chat["provider"] = cfg.provider
    chat["model"] = cfg.chat_model
    return {**state, "llm": cfg.public(), "chat": chat}


def leader():
    global _leader
    if _leader is None:
        from .agent import Bandleader
        _leader = Bandleader(band)
        log.info("bandleader provider=%s model=%s",
                 _leader.cfg.provider, _leader.cfg.chat_model)
    return _leader


@app.on_event("startup")
def _warm_model():
    """Load the small model in the background at startup so the first layer is quick."""
    import threading
    threading.Thread(target=lambda: band.tiers.small.warm(), daemon=True).start()


@app.exception_handler(BackendError)
async def backend_error(_, exc: BackendError):
    return JSONResponse({"error": str(exc)}, status_code=502)


@app.exception_handler(KeyError)
async def key_error(_, exc: KeyError):
    return JSONResponse({"error": str(exc)}, status_code=404)


@app.exception_handler(ValueError)
async def value_error(_, exc: ValueError):
    return JSONResponse({"error": str(exc)}, status_code=400)


class Config(BaseModel):
    bpm: Optional[float] = None
    bars: Optional[int] = None
    key: Optional[str] = None
    style: Optional[str] = None


class AddLayer(BaseModel):
    instrument: str
    description: Optional[str] = ""
    tier: Optional[str] = "small"
    follow: Optional[str] = None  # None = preset default for the instrument
    strength: float = 0.82
    gain_db: float = -5.0


class Regen(BaseModel):
    description: Optional[str] = None
    tier: Optional[str] = None
    variation: Optional[float] = None
    follow: Optional[str] = None
    tweak: bool = False  # description steers this take only (slot tweak from a front end)


class PunchIn(BaseModel):
    bar_from: int
    bar_to: Optional[int] = None
    description: Optional[str] = None
    tier: Optional[str] = None


class SetLayer(BaseModel):
    gain_db: Optional[float] = None
    muted: Optional[bool] = None


class AutoNext(BaseModel):
    max_layers: int = Field(5, ge=1, le=8)


class Chat(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class Prompt(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    selected: Optional[str] = None       # layer id or name of the selected AI slot
    tweak_amount: float = Field(0.55, ge=0.45, le=0.65)
    plan_only: bool = False              # tests: return the plan without generating


@app.get("/api/session")
def get_session():
    return _with_meta(band.state())


@app.post("/api/session")
def configure(cfg: Config):
    band.configure(cfg.bpm, cfg.bars, cfg.key, cfg.style)
    return _with_meta(band.state())


@app.post("/api/reset")
def reset():
    band.clear()
    return _with_meta(band.state())


@app.post("/api/warm")
def warm():
    band.tiers.small.warm()
    return {"ok": True}


@app.post("/api/input")
async def upload_input(file: UploadFile = File(...), bpm: Optional[float] = Form(None),
                       bars: Optional[int] = Form(None), beats_per_bar: Optional[int] = Form(None)):
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "recording too large (max 25 MB)")
    band.set_input(data, bpm, bars, beats_per_bar)
    return _with_meta(band.state())


@app.post("/api/layers/import")
async def import_layer(file: UploadFile = File(...), name: Optional[str] = Form(None),
                       bpm: Optional[float] = Form(None), beats_per_bar: Optional[int] = Form(None)):
    """Any front-end slot (your recording, a library loop) as an editable layer."""
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "loop too large (max 25 MB)")
    layer = band.import_layer(data, name or "", bpm, beats_per_bar)
    return {"layer": layer.to_json(), "session": band.state()}


@app.post("/api/layers/{layer_id}/restore")
def restore_layer(layer_id: str):
    band.restore(layer_id)
    return band.state()


@app.post("/api/layers")
def add_layer(body: AddLayer):
    band.add_layer(body.instrument, body.description or "", body.tier or "small", body.follow,
                   body.strength, body.gain_db)
    return _with_meta(band.state())


@app.post("/api/layers/{layer_id}/regenerate")
def regenerate(layer_id: str, body: Regen):
    band.regenerate(layer_id, body.description, body.tier, body.variation, body.follow,
                    tweak=body.tweak)
    return _with_meta(band.state())


@app.post("/api/layers/{layer_id}/punch")
def punch(layer_id: str, body: PunchIn):
    band.punch_in(layer_id, body.bar_from, body.bar_to, body.description, body.tier)
    return _with_meta(band.state())


@app.patch("/api/layers/{layer_id}")
def set_layer(layer_id: str, body: SetLayer):
    band.set_layer(layer_id, body.gain_db, body.muted)
    return _with_meta(band.state())


@app.delete("/api/layers/{layer_id}")
def delete_layer(layer_id: str):
    band.remove(layer_id)
    return _with_meta(band.state())


@app.post("/api/chat")
def chat(body: Chat):
    try:
        out = leader().chat(body.message)
    except Exception as e:  # surface agent errors to the UI instead of a blank 500
        log.exception("agent failed")
        raise HTTPException(500, f"agent error: {e}")
    return {**out, "session": _with_meta(band.state())}


@app.post("/api/prompt")
def prompt(body: Prompt):
    """One prompt box: LLM plans, code checks the plan against the words, code runs it."""
    from .planner import make_plan, run
    st = band.state()
    selected = None
    if body.selected:
        try:
            selected = band.find(body.selected).name
        except KeyError:
            selected = None
    out = make_plan(body.text, st, selected)
    actions = [] if body.plan_only else run(band, out["plan"], body.text, body.tweak_amount)
    return {"plan": out["plan"].model_dump(exclude_none=True), "by": out["by"], "checks": out["checks"],
            "plan_seconds": out["plan_seconds"], "actions": actions, "session": _with_meta(band.state())}


@app.post("/api/auto/next")
def auto_next(body: AutoNext):
    """Auto band: measure the mix, pick the next instrument (LLM, else rules), add it."""
    from .auto import next_layer
    return {**next_layer(band, body.max_layers), "session": _with_meta(band.state())}


@app.get("/api/export")
def export():
    return FileResponse(band.export_mix(), media_type="audio/wav", filename="overdub-mix.wav")


@app.get("/files/{name}")
def files(name: str):
    path = (DATA / name).resolve()
    if path.parent != DATA.resolve() or not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav",
                        headers={"Cache-Control": "no-store"})


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
