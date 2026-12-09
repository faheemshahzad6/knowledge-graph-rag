"""The fixed schema. Extraction may only emit these entity and relation types."""

from dataclasses import dataclass

ENTITY_TYPES = ("contract", "supplier", "part", "plant")

# relation name -> (subject type, object type)
RELATIONS = {
    "WITH_SUPPLIER": ("contract", "supplier"),
    "COVERS_PART": ("contract", "part"),
    "DELIVERS_TO": ("contract", "plant"),
}


@dataclass(frozen=True)
class Triple:
    subject: str  # canonical id of the subject entity
    relation: str
    object: str  # canonical id of the object entity
    passage_id: str

    def key(self) -> tuple[str, str, str]:
        return (self.subject, self.relation, self.object)
