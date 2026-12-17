"""Graph schema. Star-shaped around Scheme on purpose: small local LLMs extract 'scheme -> relation -> object'
facts far more reliably than arbitrary triples, and scheme-centred facts are exactly what stops answers
from mixing figures of different schemes."""
RELATIONS = {  # relation -> label of the object node
    "OFFERS": "Benefit",
    "REQUIRES_ELIGIBILITY": "EligibilityRule",
    "REQUIRES_DOC": "RequiredDocument",
    "ADMINISTERED_BY": "Department",
    "TARGETS": "BeneficiaryGroup",
}
LABELS = ["Scheme", *sorted(set(RELATIONS.values())), "Chunk"]
EXTRA_RELATIONS = {"MENTIONED_IN": ("Scheme", "Chunk"), "EVIDENCED_BY": (None, "Chunk")}

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {"facts": {"type": "array", "items": {"type": "object", "properties": {
        "scheme": {"type": "string"},
        "relation": {"type": "string", "enum": list(RELATIONS)},
        "object": {"type": "string"},
        "evidence": {"type": "string"},
    }, "required": ["scheme", "relation", "object", "evidence"]}}},
    "required": ["facts"],
}
