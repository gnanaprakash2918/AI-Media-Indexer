"""Soft preferences for unconstrained All media searches."""

from dataclasses import dataclass

from indexer.providers.prompts.scene_v1 import Intent
from indexer.search.parse import spoken_topic

VISUAL = frozenset({"frame", "object", "mask", "face"})
SPEECH = frozenset({"transcript", "keyword", "bm25", "voice"})
SOUND = frozenset({"sound"})
SCREEN = frozenset({"ocr"})


@dataclass(frozen=True)
class MediaIntent:
    visual: str
    speech: str
    screen: str
    focus: frozenset[str] = frozenset()
    sound: str = ""

    def retrieval_weights(self):
        """The combined list already reflects all requested channels."""
        if not self.focus:
            return {}
        return {
            "combined": 1.0,
            "terms": 1.0 if self.focus & SPEECH else 0.35,
            "frames": 1.0 if self.focus & VISUAL else 0.35,
        }

    def channel_weights(self):
        """Keep object presence and scene similarity separate for action requests."""
        if not self.focus:
            return {}
        weights = dict.fromkeys(self.focus, 1.0)
        if self.focus == VISUAL:
            # Keep the excerpt available for inspection. Its content cannot
            # establish a requested sight or activity.
            weights.update(dict.fromkeys(SPEECH, 0.0))
        if self.focus & VISUAL:
            # An object class cannot establish the requested attribute or action.
            weights.update(object=0.55, mask=0.55)
        return weights


def media_intent(query: str, decision: Intent | None = None) -> MediaIntent:
    """Translate a validated model decision into retrieval channels, without guessing."""
    if decision is None:
        if topic := spoken_topic(query.strip()):
            return MediaIntent(query, topic, query, SPEECH)
        return MediaIntent(query, query, query)
    focus: frozenset[str] = frozenset()
    if decision.kind in ("motion", "appearance") or decision.visual:
        focus |= VISUAL
    if decision.speech:
        focus |= SPEECH
    if decision.screen:
        focus |= SCREEN
    if decision.sound:
        focus |= SOUND
    return MediaIntent(
        decision.visual or query,
        decision.speech or query,
        decision.screen or query,
        focus,
        decision.sound,
    )
