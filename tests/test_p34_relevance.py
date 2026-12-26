"""Second set of caption searches, added after ranking changes for the development cases."""

from test_p22_relevance import add_cases, caption_ranks, lookup

from indexer.search import rerank

PROBES = (
    ("camera lens", "Move the lens near the camera", "Clean the camera lens"),
    ("air filter", "The filter needs more air", "Change the air filter"),
    ("ice cream", "Leave the cream on ice", "I ordered ice cream"),
    ("ring", "Bring your coat", "A silver ring"),
    ("robot 8", "robot 81", "Reset robot 8 now"),
    ("room ９", "room 98", "Wait in room 9"),
    ("C#", "We offer C courses", "Learn C# here"),
    ("SÃO PAULO", "Sao Paulo", "Sa\u0303o Paulo"),
    ("パン", "パンダ", "ハ\u309aン"),
    ("서울", "서울역", "\u1109\u1165\u110b\u116e\u11af"),
    ("When do they mention Osaka?", "OsakaBay", "Back in Osaka"),
    ("When was the river mentioned?", "the riverbank", "Walk by the river"),
    ("Where does the transcript mention கோவில்?", "பெயர்", "கோவில் திறந்தது"),
    ("تذكرة سفر", "سفر بدون تذكرة", "تذكرة سفر"),
    ('"Play Now"', "play now", "Play Now"),
    ('"Table_7%"', "TableA7x", "Table_7%"),
)

NEGATIVES = (
    '"PLAY NOW"',
    '"São Paulo"',
    '"Table_8%"',
    '"room ９"',
    "C++",
    "no matching caption exists",
    "metal gateway",
    "retired name",
)


async def test_unseen_wording_and_absent_captions(search_catalog, monkeypatch):
    monkeypatch.setattr(rerank.local, "enabled", lambda *_: False)
    catalog = await add_cases(search_catalog, PROBES)
    ranks, neural = await caption_ranks(catalog, PROBES)
    negatives = [bool((await lookup(catalog, q))["items"]) for q in NEGATIVES]
    print("Caption ranks at five", ranks, "false matches", negatives)
    assert neural == 0
    assert ranks == [1] * len(PROBES)
    assert not any(negatives)
