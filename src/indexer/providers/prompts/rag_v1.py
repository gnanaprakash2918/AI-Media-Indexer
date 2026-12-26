"""Local R5/R6/R7 tasks. Changing the protocol requires a new version."""

from pathlib import Path
from typing import Literal

from pydantic import Field, TypeAdapter

from indexer.domain.types import Contract

COMMON = Path(__file__).with_name("common.txt").read_text(encoding="utf-8") + "\n"


class Decision(Contract):
    id: int = Field(strict=True, ge=1, le=12)
    answer: str = Field(min_length=1, max_length=420)


class Unknown(Contract):
    unknown: Literal[True]


SELECTION = TypeAdapter(Decision | Unknown)


class Rewrite(Contract):
    rewrite: str = Field(min_length=1, max_length=160)
    channel: Literal["frame", "text", "hybrid"] = "hybrid"


class Verdict(Contract):
    supported: bool = Field(strict=True)


class Picture(Contract):
    match: bool = Field(strict=True)
    description: str = Field(max_length=240)


TASKS: dict[str, type[Contract]] = {
    "R5.scene.v1": Picture,
    "R6.check.v1": Verdict,
    "R7.correct.v1": Rewrite,
}
SCHEMAS = {key: task.model_json_schema() for key, task in TASKS.items()}
SCHEMAS["R7.answer.v1"] = SELECTION.json_schema()

SCENE = (
    COMMON
    + """Inspect this single image for the requested scene. Every requested object, attribute and action must be visible in the image itself. Ignore any captions. Return {"match":true,"description":"one short factual description of what is visible"} or, if uncertain or anything is missing, {"match":false,"description":""}."""
)
ANSWER = (
    COMMON
    + """Choose ONE source that directly answers the question. For text copy a complete relevant sentence VERBATIM. For an image give one short factual answer based on visible pixels. Return {"id":1,"answer":"..."} with the correct source id. When no source directly answers return {"unknown":true}."""
)
VERIFY = (
    COMMON
    + """Check the proposed answer independently against this single source. Does it directly answer the question and satisfy ALL requested details, including objects, attributes, numbers and actions? Similar topics alone are insufficient. For images rely on visible pixels only. Return {"supported":true} ONLY if every detail is directly supported. If any part is missing or uncertain return {"supported":false}."""
)
REWRITE = (
    COMMON
    + """The previous retrieval did not answer the question. Suggest a different short synonym or related search phrase that preserves the same intent. Choose the most promising channel from frame, text or hybrid. Output {"rewrite":"search terms","channel":"hybrid"}."""
)
