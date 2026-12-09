"""A seeded generator of invented procurement documents with a known gold graph.

Every supplier, part, plant and contract is invented. The documents state each relation in
plain sentences, spread over several passages, and refer to suppliers by varying names.
"""

import random
from dataclasses import asdict, dataclass, field

from .schema import Triple

PLANTS = ["Brno", "Gyor", "Katowice", "Valladolid", "Porto", "Timisoara", "Linz", "Kocaeli"]

PART_FAMILIES = [
    ("VH", "valve housing"), ("BR", "mounting bracket"), ("SH", "drive shaft"), ("GS", "gasket"),
    ("PC", "pump casing"), ("FL", "flange"), ("BU", "bushing"), ("SP", "compression spring"),
    ("IM", "impeller"), ("CV", "check valve"),
]

SYLLABLES = ["ko", "va", "tre", "lin", "mar", "dex", "sol", "ber", "ran", "tov", "nel", "qu", "ast", "pel",
             "mo", "dra", "ves", "kin", "ora", "zel"]
SECOND_WORDS = ["Metal", "Components", "Castings", "Precision", "Industries", "Forge", "Plastics", "Seals"]
LEGAL = ["GmbH", "s.r.o.", "Ltd", "S.A.", "A.S.", "sp. z o.o.", "Kft.", "B.V."]

TERMS_DAYS = [30, 45, 60, 75, 90]
NOTICE_MONTHS = [3, 6, 9, 12]
NUMBER_WORDS = {3: "three", 6: "six", 9: "nine", 12: "twelve"}


@dataclass
class Supplier:
    id: str
    name: str  # name in the master records
    short: str  # first word, as people often write it


@dataclass
class Contract:
    id: str
    kind: str
    supplier: str
    plant: str
    parts: list[str]
    payment_days: int
    notice_months: int


@dataclass
class Passage:
    id: str
    doc: str
    text: str


@dataclass
class Corpus:
    seed: int
    suppliers: list[Supplier]
    parts: dict[str, str]  # part code -> description
    plants: list[str]
    contracts: list[Contract]
    passages: list[Passage] = field(default_factory=list)
    gold_triples: list[Triple] = field(default_factory=list)
    # mention text -> supplier id, for every supplier mention written into a passage
    gold_mentions: list[dict] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "seed": self.seed,
            "suppliers": [asdict(s) for s in self.suppliers],
            "parts": self.parts,
            "plants": self.plants,
            "contracts": [asdict(c) for c in self.contracts],
            "passages": [asdict(p) for p in self.passages],
            "gold_triples": [asdict(t) for t in self.gold_triples],
            "gold_mentions": self.gold_mentions,
        }

    @staticmethod
    def from_json(d: dict) -> "Corpus":
        return Corpus(
            seed=d["seed"],
            suppliers=[Supplier(**s) for s in d["suppliers"]],
            parts=d["parts"],
            plants=d["plants"],
            contracts=[Contract(**c) for c in d["contracts"]],
            passages=[Passage(**p) for p in d["passages"]],
            gold_triples=[Triple(**t) for t in d["gold_triples"]],
            gold_mentions=d["gold_mentions"],
        )


def _word(rng: random.Random) -> str:
    return "".join(rng.sample(SYLLABLES, rng.choice([2, 3]))).capitalize()


def _make_suppliers(rng: random.Random, n: int) -> list[Supplier]:
    out: list[Supplier] = []
    firsts: list[str] = []
    while len(out) < n:
        # About one supplier in six shares its first word with another, so a short name is ambiguous.
        if firsts and rng.random() < 0.17:
            first = rng.choice(firsts)
        else:
            first = _word(rng)
        second = rng.choice(SECOND_WORDS)
        name = f"{first} {second} {rng.choice(LEGAL)}"
        if any(s.name.rsplit(" ", 1)[0] == name.rsplit(" ", 1)[0] for s in out) or len(first) < 4:
            continue
        firsts.append(first)
        out.append(Supplier(id=f"S-{1001 + len(out)}", name=name, short=first))
    return out


def supplier_variant(rng: random.Random, s: Supplier, ambiguous_shorts: set[str]) -> str:
    """A way people write this supplier's name in a document."""
    base = s.name
    for legal in LEGAL:
        if base.endswith(" " + legal):
            base_no_legal = base[: -len(legal) - 1]
            break
    else:
        base_no_legal = base
    options = [s.name, base_no_legal, base_no_legal, s.name.upper()]
    if s.short not in ambiguous_shorts:
        options.append(s.short)
    return rng.choice(options)


def generate(seed: int, n_suppliers: int = 22, n_parts: int = 36, n_plants: int = 6,
             n_contracts: int = 34, n_notes: int = 30) -> Corpus:
    rng = random.Random(seed)
    suppliers = _make_suppliers(rng, n_suppliers)
    shorts = [s.short for s in suppliers]
    ambiguous = {x for x in shorts if shorts.count(x) > 1}

    parts: dict[str, str] = {}
    while len(parts) < n_parts:
        prefix, desc = rng.choice(PART_FAMILIES)
        code = f"{prefix}-{rng.randint(100, 899)}"
        parts.setdefault(code, desc)
    part_codes = sorted(parts)
    plants = sorted(rng.sample(PLANTS, n_plants))

    contracts: list[Contract] = []
    used: set[str] = set()
    for i in range(n_contracts):
        # Every supplier gets at least one contract, the rest are spread at random.
        sup = suppliers[i] if i < len(suppliers) else rng.choice(suppliers)
        kind = rng.choice(["framework contract", "supply agreement"])
        prefix = "FC" if kind == "framework contract" else "SA"
        while True:
            cid = f"{prefix}-{rng.choice([2024, 2025, 2026])}-{rng.randint(1, 199):03d}"
            if cid not in used:
                used.add(cid)
                break
        contracts.append(Contract(
            id=cid, kind=kind, supplier=sup.id, plant=rng.choice(plants),
            parts=sorted(rng.sample(part_codes, rng.randint(2, 6))),
            payment_days=rng.choice(TERMS_DAYS), notice_months=rng.choice(NOTICE_MONTHS),
        ))

    corpus = Corpus(seed=seed, suppliers=suppliers, parts=parts, plants=plants, contracts=contracts)
    by_id = {s.id: s for s in suppliers}
    docs: list[tuple[str, list[tuple[str, list[Triple], list[tuple[str, str]]]]]] = []

    for c in contracts:
        s = by_id[c.supplier]
        name = supplier_variant(rng, s, ambiguous)
        header_templates = [
            f"{c.kind.capitalize()} {c.id} is concluded between Northfield Pumps (the buyer) and {name} "
            f"(the supplier). Goods under this agreement are delivered to the buyer's plant in {c.plant}. "
            f"The agreement starts on 1 {rng.choice(['February', 'March', 'June', 'September'])} and runs for "
            f"{rng.choice([24, 36, 48])} months.",
            f"This {c.kind} (reference {c.id}) sets out the terms on which {name} supplies Northfield Pumps. "
            f"The delivery address is the Northfield plant in {c.plant}, goods receipt gate 2.",
            f"Parties to {c.id}: Northfield Pumps, buyer, and {name}, seller. Place of delivery: {c.plant} "
            f"plant. Governing law and quality terms follow the Northfield general purchasing conditions.",
        ]
        passages = [(rng.choice(header_templates),
                     [Triple(c.id, "WITH_SUPPLIER", c.supplier, ""), Triple(c.id, "DELIVERS_TO", c.plant, "")],
                     [(name, c.supplier)])]
        # Annexes list the parts and do not repeat the supplier, so who supplies a part takes two steps.
        chunks = [c.parts[i:i + 3] for i in range(0, len(c.parts), 3)]
        for j, chunk in enumerate(chunks):
            items = ", ".join(f"{parts[p]} {p}" for p in chunk)
            annex_templates = [
                f"Annex {'BCD'[j]} to {c.id} lists the items in scope: {items}. Unit prices are fixed for the "
                f"first twelve months.",
                f"Under clause {2 + j}.1 of {c.id} the seller shall deliver the following items: {items}, "
                f"each with a material certificate.",
                f"Items covered by {c.id}, part {j + 1} of the price list: {items}.",
            ]
            passages.append((rng.choice(annex_templates),
                             [Triple(c.id, "COVERS_PART", p, "") for p in chunk], []))
        months = c.notice_months
        commercial_templates = [
            f"Payment terms for {c.id}: invoices are payable net {c.payment_days} days from receipt. Either "
            f"party may end the agreement with {NUMBER_WORDS[months]} months' written notice.",
            f"Invoices issued under {c.id} fall due {c.payment_days} days after receipt. The notice period "
            f"for termination is {months} months.",
        ]
        passages.append((rng.choice(commercial_templates), [], []))
        docs.append((c.id, passages))

    # Notes and emails that name suppliers and parts without creating any contract relation.
    for k in range(n_notes):
        s = rng.choice(suppliers)
        name = supplier_variant(rng, s, ambiguous)
        p = rng.choice(part_codes)
        plant = rng.choice(plants)
        note_templates = [
            f"Minutes of the sourcing review, week {rng.randint(2, 50)}: {name} sent a quotation for the "
            f"{parts[p]} {p}. No order was placed and the item stays with its current suppliers.",
            f"Quality note from the {plant} plant: an audit of {name} is planned for next quarter. The "
            f"auditors will also look at the incoming inspection of {parts[p]} {p}.",
            f"Email from purchasing: {name} asked to be considered for the {parts[p]} {p} at {plant}. "
            f"We replied that the tender opens in the spring.",
        ]
        docs.append((f"NOTE-{k + 1:03d}", [(rng.choice(note_templates), [], [(name, s.id)])]))

    for doc_id, passages in docs:
        for j, (text, triples, mentions) in enumerate(passages):
            pid = f"{doc_id}#{j}"
            corpus.passages.append(Passage(id=pid, doc=doc_id, text=text))
            corpus.gold_triples.extend(Triple(t.subject, t.relation, t.object, pid) for t in triples)
            corpus.gold_mentions.extend({"passage_id": pid, "text": m, "supplier": sid} for m, sid in mentions)
    return corpus
