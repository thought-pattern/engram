"""Tests for Knowledge Graph integration.

The runtime graph layer is read-only: queries return a list of row dicts, an
unavailable graph raises, and every public execution path rejects mutations.
MockGraphClient is an in-memory stand-in keyed on query parameters.
"""

from re import findall as re_findall, sub as re_sub
from unittest.mock import Mock, patch

from pytest import approx as pytest_approx, raises as pytest_raises

from engram.config import engram_config, graph_config
from engram.constants_artifacts import Tier
from engram.core import Engram
from engram.graph import MemGraphConnection, graph_is_empty, graph_single, is_write_cypher
from engram.service import EngramCore
from engram.template import TemplateProcessor, template_context
from tests.bolt_stub import BoltStub
from tests.support_fixtures import PROPOSITION_REFERENCE_A


def same(a, b) -> bool:
    """Case-insensitive surface comparison, matching the canonical queries."""
    result = bool(a) and bool(b) and str(a).lower() == str(b).lower()
    return result


class MockGraphClient:
    """In-memory canonical graph stand-in.

    Stores propositions as (subject, predicate, object) triples and resolves the
    canonical triple/entity queries by their parameters. Returns list[dict] and
    never raises (the connection's raise-on-failure path is exercised by the
    live smoke test).
    """

    def __init__(self) -> None:
        """Initialize the mock store."""
        self.available = True
        self.propositions: list[dict] = []  # {"subject","predicate","object"}
        self.entities: set[str] = set()
        self.vector_rows: list[dict] = []

    def execute(self, query: str, params=()) -> list:
        """Execute a mock query, returning a list of row dicts."""
        params = params or {}
        query_upper = query.upper()

        subject = params.get("subject", "")
        predicate = params.get("predicate", "")
        obj = params.get("object", "")
        name = params.get("name", "")
        keywords = params.get("keywords", [])

        if "CREATE" in query_upper or "MERGE" in query_upper:
            # Triple write (canonical Proposition or a generic relationship create).
            if subject and predicate and obj:
                self.propositions.append({"subject": subject, "predicate": predicate, "object": obj})
                self.entities.update({subject, obj})
            elif name:
                self.entities.add(name)
            result = []
            return result

        if "MATCH" in query_upper and "RETURN" in query_upper:
            scrubbed = re_sub(r"'[^']*'|\"[^\"]*\"", "''", query)
            bound_vars = set(re_findall(r"\(\s*([A-Za-z_]\w*)\s*(?::|\{|\))", scrubbed))
            bound_vars.update(re_findall(r"\[\s*([A-Za-z_]\w*)\s*(?::|\{|\])", scrubbed))
            referenced_vars = set(re_findall(r"\b([A-Za-z_]\w*)\s*\.", scrubbed))
            unbound_vars = sorted(referenced_vars - bound_vars)
            if unbound_vars:
                raise ValueError(f"Unbound Cypher variable: {unbound_vars[0]}")
            # Triple query, object unknown: subject + predicate -> object.
            if subject and predicate and not obj:
                for proposition in self.propositions:
                    if same(proposition.get("subject", ""), subject) and same(proposition.get("predicate", ""), predicate):
                        result = [{"result": proposition.get("object", "")}]
                        return result
                result = []
                return result
            # Triple query / graph_query, subject unknown: predicate + object -> subject.
            if obj and predicate and not subject:
                result = [
                    {"result": proposition.get("subject", "")}
                    for proposition in self.propositions
                    if same(proposition.get("predicate", ""), predicate) and same(proposition.get("object", ""), obj)
                ]
                return result
            # Facts by entity name (list-format graph_query and entity recall).
            if name:
                rows = []
                for proposition in self.propositions:
                    relation = proposition.get("predicate", "")
                    if same(proposition.get("subject", ""), name):
                        rows.append({"relation": relation, "target": proposition.get("object", ""), **proposition})
                    elif same(proposition.get("object", ""), name):
                        rows.append({"relation": relation, "target": proposition.get("subject", ""), **proposition})
                return rows
            # Facts that say at least ``least`` of the question's words.
            if keywords:
                result = [
                    dict(proposition)
                    for proposition in self.propositions
                    if sum(
                        word in " ".join(str(proposition.get(part, "")) for part in ("subject", "predicate", "object")).lower()
                        for word in keywords
                    )
                    >= params.get("least", 0)
                ]
                return result
            result = []
            return result

        if "DELETE" in query_upper:
            if name:
                self.propositions = [
                    proposition
                    for proposition in self.propositions
                    if not (same(proposition.get("subject", ""), name) or same(proposition.get("object", ""), name))
                ]
                self.entities.discard(name)
            result = []
            return result

        result = []
        return result

    def vector_search_propositions(self, embedding, **kwargs) -> list:
        """Return configured ANN rows for vector-recall tests."""
        del embedding, kwargs
        result = list(self.vector_rows)
        return result

    def close(self) -> None:
        """Close the mock connection."""
        pass

    def disconnect(self) -> None:
        """Disconnect the mock connection."""
        pass


def encode_fake_embeddings(texts: list[str], **kwargs) -> list:
    """Stand in for SentenceTransformer.encode: one tracked 384-dimension zero vector per text."""
    del kwargs
    vectors = []
    for _ in texts:
        vector = Mock()
        vector.tolist.return_value = [0.0] * 384
        vectors.append(vector)
    result = vectors
    return result


# Tests for the list-row helpers.


def test_graph_helpers_non_empty():
    records = [{"name": "Alice"}]
    assert not graph_is_empty(records)
    assert graph_single(records) == {"name": "Alice"}


def test_graph_helpers_empty():
    records = []
    assert graph_is_empty(records)
    assert graph_single(records) == {}


# Tests for graph operations in templates.


def test_template_graph_operations_graph_query_success():
    client = MockGraphClient()
    client.execute(
        "MERGE (s:Entity {primary_label: $subject}) CREATE (c:Proposition)",
        {"subject": "Paris", "predicate": "CAPITAL_OF", "object": "France"},
    )

    processor = TemplateProcessor()
    ctx = template_context(stars=["capital", "France"], graph_fn=client.execute)

    template = {
        "graph_query": {
            "query": (
                "MATCH (c:Proposition {predicate: $predicate, object: $object})-[hs:HAS_SUBJECT]->(:Entity) "
                "RETURN hs.surface_form as result"
            ),
            "params": {"predicate": "CAPITAL_OF", "object": "{star2}"},
            "on_success": {"text": "{result} is the capital of {star2}."},
            "on_failure": {"text": "I don't know."},
        }
    }

    result = processor.process(template, ctx)
    assert "Paris" in result
    assert "France" in result


def test_template_graph_operations_graph_query_not_found():
    client = MockGraphClient()
    processor = TemplateProcessor()
    ctx = template_context(stars=["capital", "Unknown"], graph_fn=client.execute)

    template = {
        "graph_query": {
            "query": (
                "MATCH (c:Proposition {predicate: $predicate, object: $object})-[hs:HAS_SUBJECT]->(:Entity) "
                "RETURN hs.surface_form as result"
            ),
            "params": {"predicate": "CAPITAL_OF", "object": "{star2}"},
            "on_success": {"text": "{result} is the capital."},
            "on_failure": {"text": "I don't know."},
        }
    }

    result = processor.process(template, ctx)
    assert result == "I don't know."


def test_template_graph_operations_graph_query_no_client():
    """Test graceful handling when no graph client is configured."""
    processor = TemplateProcessor()
    ctx = template_context(stars=["test"])

    template = {"graph_query": {"query": "MATCH (n) RETURN n", "on_failure": {"text": "Graph not available."}}}

    result = processor.process(template, ctx)
    assert result == "Graph not available."


def test_template_graph_operations_graph_query_callback_failure_is_visible():
    def graph_fn(internal_query, internal_params):
        del internal_query, internal_params
        raise RuntimeError("injected graph callback failure")

    processor = TemplateProcessor()
    ctx = template_context(graph_fn=graph_fn)
    template = {
        "graph_query": {
            "query": "MATCH (n) RETURN n",
            "on_empty": {"text": "Nothing known."},
            "on_failure": {"text": "Graph not available."},
        }
    }

    with pytest_raises(RuntimeError, match="injected graph callback failure"):
        processor.process(template, ctx)


def test_template_graph_operations_authoring_template_operations_are_not_supported():
    calls = []

    def graph_fn(query, params):
        calls.append((query, params))
        result = []
        return result

    processor = TemplateProcessor()
    ctx = template_context(graph_fn=graph_fn)

    for operation in ("graph_write", "graph_delete", "triple_add"):
        assert processor.process({operation: {"query": "CREATE (n)"}}, ctx) == ""

    assert calls == []


def test_template_graph_operations_graph_query_rejects_mutation_before_callback():
    calls = []

    def graph_fn(query, params):
        calls.append((query, params))
        result = []
        return result

    processor = TemplateProcessor()
    ctx = template_context(graph_fn=graph_fn)
    template = {"graph_query": {"query": "MATCH (n) DETACH DELETE n", "on_failure": {"text": "Read-only."}}}

    assert processor.process(template, ctx) == "Read-only."
    assert calls == []


def test_template_graph_operations_triple_query_object():
    client = MockGraphClient()
    client.execute(
        "MERGE (s:Entity {primary_label: $subject}) CREATE (c:Proposition)",
        {"subject": "Paris", "predicate": "CAPITAL_OF", "object": "France"},
    )

    processor = TemplateProcessor()
    ctx = template_context(stars=["Paris"], graph_fn=client.execute)

    template = {"triple_query": {"subject": "{star1}", "predicate": "CAPITAL_OF", "object": "?"}}

    result = processor.process(template, ctx)
    assert result == "France"


def test_template_graph_operations_triple_query_subject():
    client = MockGraphClient()
    client.execute(
        "MERGE (s:Entity {primary_label: $subject}) CREATE (c:Proposition)",
        {"subject": "Paris", "predicate": "CAPITAL_OF", "object": "France"},
    )

    processor = TemplateProcessor()
    ctx = template_context(graph_fn=client.execute)

    template = {"triple_query": {"subject": "?", "predicate": "CAPITAL_OF", "object": "France"}}

    result = processor.process(template, ctx)
    assert result == "Paris"


def test_template_graph_operations_triple_query_callback_failure_is_visible():
    def graph_fn(internal_query, internal_params):
        del internal_query, internal_params
        raise RuntimeError("injected triple callback failure")

    processor = TemplateProcessor()
    ctx = template_context(graph_fn=graph_fn)
    template = {"triple_query": {"subject": "Paris", "predicate": "CAPITAL_OF", "object": "?"}}

    with pytest_raises(RuntimeError, match="injected triple callback failure"):
        processor.process(template, ctx)


def test_template_graph_operations_graph_query_list_format():
    client = MockGraphClient()
    client.execute(
        "MERGE (s:Entity {primary_label: $subject}) CREATE (c:Proposition)",
        {"subject": "Alice", "predicate": "KNOWS", "object": "Bob"},
    )
    client.execute(
        "MERGE (s:Entity {primary_label: $subject}) CREATE (c:Proposition)",
        {"subject": "Alice", "predicate": "LIKES", "object": "Pizza"},
    )

    processor = TemplateProcessor()
    ctx = template_context(stars=["Alice"], graph_fn=client.execute)

    template = {
        "graph_query": {
            "query": (
                "MATCH (c:Proposition)-[:HAS_SUBJECT]->"
                "(e:Entity {primary_label: $name}) "
                "RETURN c.predicate as relation, c.object as target"
            ),
            "params": {"name": "{star1}"},
            "format": "list",
            "item_template": "{star1} {relation} {target}",
            "join": ". ",
            "on_success": {"text": "Info: {result}"},
            "on_empty": {"text": "Nothing known."},
        }
    }

    result = processor.process(template, ctx)
    assert result == "Info: Alice KNOWS Bob. Alice LIKES Pizza"


# ENGRAM exposes graph recall only through every runtime path.


def test_read_only_graph_wiring_is_write_cypher_detects_mutations():
    assert is_write_cypher("MATCH (c:Proposition) CREATE (x:Proposition) RETURN x")
    assert is_write_cypher("MERGE (n:Entity {primary_label: 'X'})")
    assert is_write_cypher("MATCH (n) DETACH DELETE n")
    assert is_write_cypher("MATCH (c) SET c.x = 1")
    assert not is_write_cypher("MATCH (c:Proposition)-[:HAS_SUBJECT]->(e:Entity) RETURN c LIMIT 1")
    assert not is_write_cypher("")


def test_read_only_graph_wiring_is_write_cypher_refuses_procedures_and_imports():
    # Stored procedures can mutate regardless of the query's shape, and
    # LOAD CSV imports data -- both are refused on the recall-only path.
    assert is_write_cypher("CALL mg.load_all()")
    assert is_write_cypher("call db.labels() YIELD label RETURN label")
    assert is_write_cypher("LOAD CSV FROM 'rows.csv' AS row RETURN row")
    # 'called'/'loading' as plain words in string literals do not trip the
    # whole-word guard.
    assert not is_write_cypher("MATCH (c:Proposition) WHERE c.subject = 'so-called expert' RETURN c")


def test_read_only_graph_wiring_graph_read_fn_passes_reads():
    client = MockGraphClient()
    client.propositions.append({"subject": "Athens", "predicate": "located in", "object": "Greece"})
    with patch("engram.core.connect_graph", return_value=client) as connect_graph:
        engram = Engram(config=engram_config(graph=graph_config(enabled=True)))
    connect_graph.assert_called_once()
    rows = engram.graph_read_fn("MATCH (c:Proposition) RETURN c.object AS result", {"subject": "Athens", "predicate": "located in"})
    assert rows == [{"result": "Greece"}]


def test_read_only_graph_wiring_unavailable_enabled_graph_is_optional():
    client = MockGraphClient()
    client.available = False
    with patch("engram.core.connect_graph", return_value=client):
        engram = Engram(config=engram_config(graph=graph_config(enabled=True)))

    assert engram.component_status.get("graph", {}) == {"enabled": True, "ready": False}
    assert engram.graph_query("RETURN 1") == []
    local_result = engram.query("ordinary local request")
    assert "matches" in local_result
    assert local_result.get("matches", []) == []


def test_read_only_graph_wiring_transport_neutral_status_reports_enabled_component_readiness():
    client = MockGraphClient()
    with patch("engram.core.connect_graph", return_value=client):
        engram = Engram(config=engram_config(graph=graph_config(enabled=True)))

    core = EngramCore(engram)

    assert core.status().get("components", {}) == {
        "nltk": {"enabled": True, "ready": True},
        "graph": {"enabled": True, "ready": True},
        "vector": {"enabled": False, "ready": False},
        "sparse": {"enabled": False, "ready": False},
        "spacy": {"enabled": True, "ready": True},
        "semantic": {"enabled": False, "ready": False, "error": "", "artifact_identity": {}},
        "reranker": {
            "enabled": False,
            "ready": False,
            "implementation": "transparent_logistic",
            "requests": 0,
            "completed": 0,
            "fallbacks": 0,
            "cancellations": 0,
            "last_reason": "disabled",
        },
        "utility": {
            "enabled": False,
            "ready": False,
            "plugins": {
                "arithmetic": {"enabled": False, "ready": False},
                "boolean": {"enabled": False, "ready": False},
                "set": {"enabled": False, "ready": False},
                "date_time": {"enabled": False, "ready": False},
                "unit_conversion": {"enabled": False, "ready": False},
                "version": {"enabled": False, "ready": False},
                "identifier": {"enabled": False, "ready": False},
            },
        },
    }


def test_read_only_graph_wiring_graph_read_fn_refuses_writes():
    client = MockGraphClient()
    with patch("engram.core.connect_graph", return_value=client) as connect_graph:
        engram = Engram(config=engram_config(graph=graph_config(enabled=True)))
    connect_graph.assert_called_once()
    before = len(client.propositions)
    with pytest_raises(ValueError, match="read-only"):
        engram.graph_read_fn(
            "MERGE (s:Entity {primary_label: $subject}) CREATE (c:Proposition)",
            {"subject": "Paris", "predicate": "located in", "object": "France"},
        )
    assert len(client.propositions) == before  # the write never reached the graph


def test_read_only_graph_wiring_connection_has_no_writer_and_rejects_before_connecting():
    client = MemGraphConnection()

    with pytest_raises(ValueError, match="read-only"):
        client.execute("CREATE (n)")
    assert client.driver == ()


def test_read_only_graph_wiring_internal_vector_search_is_fixed_and_generic_call_stays_refused():
    stub = BoltStub()
    stub.row_queue = [[], [{"reached": 0}]]
    client = MemGraphConnection(host="127.0.0.1", port=stub.port)
    try:
        assert client.connect()
        rows = client.vector_search_propositions(
            [0.0, 1.0], index_name="proposition_embeddings", limit=25, min_similarity=0.5, evaluation_time="2026-08-12T16:00:00Z"
        )

        assert rows == []
        # The fact read, then the index reach read that finds no further row at the floor.
        query, params = stub.queries[0]
        assert "CALL vector_search.search" in query
        assert params.get("limit", 0) == 25
        assert params.get("window", 0) == 25
        sent = len(stub.queries)
        with pytest_raises(ValueError, match="read-only"):
            client.execute("CALL vector_search.search('x', 1, [1.0]) YIELD node RETURN node")
        assert len(stub.queries) == sent == 2
    finally:
        client.disconnect()
        stub.close()


def test_read_only_graph_wiring_vector_graph_fallback_phrases_semantic_proposition():
    client = MockGraphClient()
    client.vector_rows = [
        {
            "proposition_id": "proposition-1",
            "subject": "Water",
            "predicate": "boils at",
            "object": "100 degrees Celsius",
            "similarity": 0.81,
        }
    ]
    config = engram_config(graph=graph_config(enabled=True, vector_enabled=True))
    embedding_model = Mock()
    embedding_model.encode.side_effect = encode_fake_embeddings
    with (
        patch("engram.core.connect_graph", return_value=client),
        patch("engram.graph_recall.SentenceTransformer", return_value=embedding_model) as load_model,
    ):
        engram = Engram(config=config)
    load_model.assert_called_once()
    engram.encode_graph_query = lambda text: [0.0] * 384

    result = engram.graph_lookup("Explain the phase transition temperature")

    assert "Water" in result
    assert "100 degrees Celsius" in result


def test_read_only_graph_wiring_vector_support_retrieves_scoped_response_on_keyword_miss():
    client = MockGraphClient()
    client.vector_rows = [
        {
            "proposition_id": PROPOSITION_REFERENCE_A.get("id", ""),
            "subject": "Western Roman Empire",
            "predicate": "declined because",
            "object": "overlapping pressures",
            "similarity": 0.84,
        }
    ]
    config = engram_config(graph=graph_config(enabled=True, vector_enabled=True, vector_weight=0.75))
    embedding_model = Mock()
    embedding_model.encode.side_effect = encode_fake_embeddings
    with (
        patch("engram.core.connect_graph", return_value=client),
        patch("engram.graph_recall.SentenceTransformer", return_value=embedding_model) as load_model,
    ):
        engram = Engram(config=config)
    load_model.assert_called_once()
    engram.encode_graph_query = lambda text: [0.0] * 384
    core = EngramCore(engram)
    core.learn_response(
        "Why did Rome fall?",
        "Rome declined through overlapping political and military pressures.",
        request_id="learn-1",
        namespace="support",
        context_fingerprint="local",
        metadata={"support": [PROPOSITION_REFERENCE_A]},
    )

    proposal = core.propose("zygomatic quasar lattice", request_id="proposal-1", namespace="support", context_fingerprint="local")

    candidates = proposal.get("candidates", [])
    assert len(candidates) == 1
    retrieval = candidates[0].get("retrieval", {})
    assert retrieval.get("selected", "") == "vector"
    assert "keyword_score" in retrieval
    assert retrieval.get("keyword_score", 0.0) == 0.0
    assert retrieval.get("vector_score", 0.0) == pytest_approx(0.63)


def test_read_only_graph_wiring_triple_query_wired_through_response_path():
    """A stored `<triple_query>` statement resolves through pattern_query."""
    client = MockGraphClient()
    client.propositions.append({"subject": "Athens", "predicate": "located in", "object": "Greece"})
    with patch("engram.core.connect_graph", return_value=client) as connect_graph:
        engram = Engram(config=engram_config(graph=graph_config(enabled=True)))
    connect_graph.assert_called_once()
    engram.store(
        text="",
        pattern="WHERE IS ATHENS",
        template={"triple_query": {"subject": "Athens", "predicate": "located in", "object": "?"}},
        tier=Tier.STATIC,
    )
    result = engram.pattern_query("where is athens")
    assert result and result[2] == "Greece"


def test_read_only_graph_wiring_removed_authoring_template_is_inert_through_response_path():
    client = MockGraphClient()
    with patch("engram.core.connect_graph", return_value=client) as connect_graph:
        engram = Engram(config=engram_config(graph=graph_config(enabled=True)))
    connect_graph.assert_called_once()
    engram.store(
        text="",
        pattern="ADD PARIS",
        template={"triple_add": {"subject": "Paris", "predicate": "located in", "object": "France"}},
        tier=Tier.STATIC,
    )
    before = len(client.propositions)
    engram.pattern_query("add paris")
    assert len(client.propositions) == before
