"""R7.answer.v2 permits a pointer to one text cue. Pictures still use v1."""

from pydantic import Field, TypeAdapter

from indexer.domain.types import Contract
from indexer.providers.prompts import rag_v1


class Pointer(Contract):
    id: int = Field(strict=True, ge=1, le=12)


# Continue to validate explicit quotations from v1 models before accepting them.
SELECTION = TypeAdapter(Pointer | rag_v1.Decision | rag_v1.Unknown)
SCHEMAS = {
    "R7.answer.v2": SELECTION.json_schema(),
    "R6.check.v2": rag_v1.Verdict.model_json_schema(),
}
CHECK = (
    rag_v1.COMMON + "Decide if this source alone gives a direct answer to the question. "
    "Check the exact subject, the requested property and any conditions in the question. "
    "Accept paraphrases and answers in the original language. Other details may appear in the source. "
    "Reject if the fact is missing, uncertain, contradicted, about a different subject or requires a guess. "
    'Return {"supported":true} or {"supported":false}.'
)


def selection(first_id: int, single: bool) -> str:
    # Never demonstrate a reference that has already been removed from the packet.
    if type(first_id) is not int or not 1 <= first_id <= 12:
        raise ValueError("Invalid evidence reference")
    if not single:
        return rag_v1.ANSWER.replace('"id":1', f'"id":{first_id}')
    return (
        rag_v1.COMMON + "Select ONE source that directly answers the question in any language. "
        "The source must give the requested fact about the correct subject. "
        "A paraphrase is allowed. A similar topic is insufficient. "
        f'Return only its original evidence ID as {{"id":{first_id}}}. '
        'If the facts conflict or no single source is sufficient return {"unknown":true}.'
    )
