from knowledge_graph_rag.corpus import Passage, generate
from knowledge_graph_rag.extract import parse_json_list, triple_scores, validate
from knowledge_graph_rag.grade import grade
from knowledge_graph_rag.graph import build_graph, gold_query, node, query
from knowledge_graph_rag.questions import generate_questions
from knowledge_graph_rag.resolve import PlantResolver, SupplierResolver, normalise, part_code
from knowledge_graph_rag.schema import Triple
from knowledge_graph_rag.stats import mcnemar_exact

MASTER = {"S-1": "Kinlin Industries Ltd", "S-2": "Kinlin Precision sp. z o.o.", "S-3": "Vessol Metal s.r.o."}


def test_normalise_drops_legal_form_and_case():
    assert normalise("KINLIN PRECISION SP. Z O.O.") == "kinlin precision"
    assert normalise("Vessol Metal s.r.o.") == "vessol metal"


def test_resolver_rules():
    r = SupplierResolver(MASTER)
    assert r.resolve("Vessol").id == "S-3"
    assert r.resolve("VESSOL METAL S.R.O.").rule == "exact"
    amb = r.resolve("Kinlin")
    assert amb.id is None and amb.rule == "ambiguous"
    assert r.resolve("Vesol Metal").id == "S-3"
    assert r.resolve("Totally Different Co").id is None


def test_part_code():
    assert part_code("valve housing vh-220") == "VH-220"
    assert part_code("no code here") is None


def triples():
    return [Triple("C1", "WITH_SUPPLIER", "S-1", "p1"), Triple("C1", "COVERS_PART", "VH-220", "p2"),
            Triple("C1", "DELIVERS_TO", "Brno", "p1"), Triple("C2", "WITH_SUPPLIER", "S-3", "p3"),
            Triple("C2", "COVERS_PART", "VH-220", "p4"), Triple("C2", "DELIVERS_TO", "Linz", "p3"),
            Triple("C3", "WITH_SUPPLIER", "S-3", "p5"), Triple("C3", "DELIVERS_TO", "Brno", "p5")]


def test_two_hop_query_uses_any_contracts():
    assert gold_query(triples(), "supplier", [("part", "VH-220")]) == ["S-1", "S-3"]
    # S-3 supplies VH-220 under C2 and Brno under C3, so it counts for both anchors.
    assert gold_query(triples(), "supplier", [("part", "VH-220"), ("plant", "Brno")]) == ["S-1", "S-3"]
    assert gold_query(triples(), "contract", [("supplier", "S-3"), ("plant", "Brno")]) == ["C3"]


def test_query_keeps_source_passages():
    found, paths = query(build_graph(triples()), "supplier", [node("part", "VH-220")])
    assert found == ["S-1", "S-3"]
    assert {e["passage_id"] for e in paths["S-1"]} == {"p1", "p2"}


def test_validate_rejects_off_schema_and_uncopied_values():
    p = Passage("FC-2025-001#0", "FC-2025-001", "Parties to FC-2025-001: Northfield Pumps and Vessol Metal. "
                "Place of delivery: Brno plant.")
    raw = parse_json_list('[{"contract": "FC-2025-001", "relation": "WITH_SUPPLIER", "object": "Vessol Metal"},'
                          '{"contract": "FC-2025-001", "relation": "OWNS", "object": "Brno"},'
                          '{"contract": "FC-2025-001", "relation": "DELIVERS_TO", "object": "Paris"}]')
    kept, issues = validate(raw, p, SupplierResolver(MASTER), PlantResolver(["Brno", "Linz"]), None)
    assert [t.key() for t in kept] == [("FC-2025-001", "WITH_SUPPLIER", "S-3")]
    assert len(issues) == 2


def test_triple_scores():
    s = triple_scores(triples()[:3] + [Triple("C9", "COVERS_PART", "X", "p")], triples())
    assert s["correct"] == 3 and s["precision"] == 0.75 and s["recall"] == 3 / 8


def test_grading():
    r = SupplierResolver(MASTER)
    assert grade("supplier", ["S-1", "S-3"], "text\nANSWER: Kinlin Industries Ltd; Vessol Metal", r)["correct"]
    g = grade("supplier", ["S-1", "S-3"], "ANSWER: Vessol Metal (FC-2025-001)", r)
    assert not g["correct"] and g["recall"] == 0.5 and g["precision"] == 1.0
    assert grade("count", 3, "ANSWER: three", r)["correct"]
    assert grade("days", 60, "ANSWER: net 60 days", r)["correct"]
    assert not grade("days", 60, "ANSWER: 60 or 90 days", r)["correct"]
    assert grade("months", 6, "ANSWER: six months, from 1 March", r)["correct"]
    assert grade("part", ["BR-118", "VH-220"], "ANSWER: VH-220; BR-118", r)["correct"]


def test_generation_is_deterministic():
    a, b = generate(3), generate(3)
    assert a.to_json() == b.to_json()
    assert generate_questions(a, 3, 1) == generate_questions(b, 3, 1)


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) < 0.01


def test_legal_form_without_final_dot():
    r = SupplierResolver(MASTER)
    assert normalise("Vessol Metal s.r.o") == "vessol metal"
    assert grade("supplier", ["S-3"], "ANSWER: Vessol Metal s.r.o.", r)["correct"]
    assert grade("supplier", ["S-2"], "ANSWER: Kinlin Precision sp. z o.o.", r)["correct"]


def test_bm25_matches_exact_identifier():
    from knowledge_graph_rag.retrieve import BM25, tokens

    assert "fc-2024-068" in tokens("Invoices under FC-2024-068 are due")
    ps = [Passage("a", "a", "Payment terms for FC-2024-068: net 60 days."),
          Passage("b", "b", "Payment terms for FC-2024-086: net 30 days.")]
    s = BM25(ps).scores("What are the payment terms of FC-2024-068?")
    assert s[0] > s[1]
