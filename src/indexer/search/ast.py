from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from indexer.domain.types import ID, Contract

Channel = Literal[
    "asr",
    "subtitle",
    "image",
    "caption",
    "ocr",
    "sound",
    "object",
    "face",
    "speaker",
    "action",
    "entity",
    "metadata",
]


class Match(Contract):
    exact: ID | None = None
    phrase: ID | None = None
    term: ID | None = None
    category: ID | None = Field(None, alias="class")
    entity_alias: ID | None = None
    role: Literal["spoke", "seen", "mentioned"] | None = None

    @model_validator(mode="after")
    def valid(self) -> Self:
        if bool(self.role) != bool(self.entity_alias) or not any(
            [self.exact, self.phrase, self.term, self.category, self.entity_alias]
        ):
            raise ValueError("Incomplete match")
        return self


class Binding(Contract):
    id: ID
    channel: Channel
    match: Match
    unit: Literal["turn", "observation"] | None = None


class Pair(Contract):
    a: ID
    b: ID


class Gap(Pair):
    op: Literal["before", "near"]
    min_ms: int = Field(default=0, ge=0)
    max_ms: int = Field(ge=0, le=432000000)


class Compare(Pair):
    op: Literal["overlaps", "same_entity", "distinct"]


class Without(Contract):
    op: Literal["without"]
    channel: Channel
    match: Match
    start: ID = Field(alias="from")
    end: ID = Field(alias="to")


Rule = Annotated[Gap | Compare | Without, Field(discriminator="op")]


class Alternative(Contract):
    anchor: ID
    bindings: tuple[Binding, ...] = Field(min_length=1, max_length=8)
    rules: tuple[Rule, ...] = Field(max_length=16)

    @model_validator(mode="after")
    def validate_rules(self) -> Self:
        names = {b.id for b in self.bindings}
        if len(names) != len(self.bindings) or self.anchor not in names:
            raise ValueError("Invalid alias")
        for rule in self.rules:
            if isinstance(rule, Without):
                if rule.start not in {name + ".start" for name in names} or rule.end not in {
                    name + ".end" for name in names
                }:
                    raise ValueError("Invalid envelope")
                if not rule.match.category or any(
                    (rule.match.term, rule.match.entity_alias, rule.match.phrase, rule.match.exact)
                ):
                    raise ValueError("Expected a bounded class exclusion")
            elif rule.a not in names or rule.b not in names or rule.a == rule.b:
                raise ValueError("Invalid binding")
            elif isinstance(rule, Gap) and rule.min_ms > rule.max_ms:
                raise ValueError("Contradictory gap")
        return self


class Plan(Contract):
    model_config = ConfigDict(strict=True)
    version: Literal[1]
    output: Literal["moments"]
    group_by: Literal["occurrence"]
    alternatives: tuple[Alternative, ...] = Field(min_length=1, max_length=8)
