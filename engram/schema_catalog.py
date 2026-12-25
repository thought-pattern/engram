"""Independent static and live catalog contracts for Engram Memgraph DDL."""

from importlib.resources import files
from re import IGNORECASE, MULTILINE, compile as re_compile

# A label index has no properties; single and composite node property indexes carry their ordered property tuple.
ORDINARY_INDEX_PATTERN = re_compile(
    r"CREATE\s+INDEX\s+ON\s+:(?P<label>[A-Za-z][A-Za-z0-9_]*)"
    r"(?:\((?P<properties>[A-Za-z][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z][A-Za-z0-9_]*)*)\))?",
    IGNORECASE,
)
TEXT_INDEX_PATTERN = re_compile(
    r"CREATE\s+TEXT\s+INDEX\s+(?P<name>[A-Za-z][A-Za-z0-9_]*)\s+ON\s+:"
    r"(?P<label>[A-Za-z][A-Za-z0-9_]*)\((?P<properties>[^)]+)\)",
    IGNORECASE,
)
VECTOR_INDEX_PATTERN = re_compile(
    r"CREATE\s+VECTOR\s+(?P<edge>EDGE\s+)?INDEX\s+"
    r"(?P<name>[A-Za-z][A-Za-z0-9_]*)\s+ON\s+:"
    r"(?P<label>[A-Za-z][A-Za-z0-9_]*)"
    r"\((?P<property>[A-Za-z][A-Za-z0-9_]*)\)\s+"
    r"WITH\s+CONFIG\s*\{(?P<config>.*)\}",
    IGNORECASE,
)
UNIQUE_CONSTRAINT_PATTERN = re_compile(
    r"CREATE\s+CONSTRAINT\s+ON\s+\((?P<variable>[A-Za-z][A-Za-z0-9_]*):"
    r"(?P<label>[A-Za-z][A-Za-z0-9_]*)\)\s+ASSERT\s+"
    r"(?P=variable)\.(?P<property>[A-Za-z][A-Za-z0-9_]*)\s+IS\s+UNIQUE",
    IGNORECASE,
)
EXISTS_CONSTRAINT_PATTERN = re_compile(
    r"CREATE\s+CONSTRAINT\s+ON\s+\((?P<variable>[A-Za-z][A-Za-z0-9_]*):"
    r"(?P<label>[A-Za-z][A-Za-z0-9_]*)\)\s+ASSERT\s+EXISTS\s*\("
    r"(?P=variable)\.(?P<property>[A-Za-z][A-Za-z0-9_]*)\)",
    IGNORECASE,
)
RELATIONSHIP_PATTERN = re_compile(
    r"^//\s+(?P<origin>[A-Za-z][A-Za-z0-9_]*)\s+-\[:" r"(?P<relationship>[A-Z][A-Z0-9_]*)\]->\s+(?P<target>.+?)\s*$",
    MULTILINE,
)
# One "field": value entry of a closed vector configuration map, followed by a comma or
# the end of the map. Values are a quoted string without escapes or an unsigned decimal
# integer without leading zeros; fractions, exponents, signs, and other syntax do not match.
VECTOR_CONFIG_ENTRY_PATTERN = re_compile(
    r'\s*"(?P<name>[A-Za-z_][A-Za-z0-9_]*)"\s*:\s*(?P<value>"[^"\\]*"|0|[1-9][0-9]*)\s*(?P<separator>,|\Z)'
)
VECTOR_CONFIG_INTEGER_FIELDS = {"dimension", "capacity", "resize_coefficient"}
VECTOR_CONFIG_TEXT_FIELDS = {"metric", "scalar_kind"}
TEXT_INDEX_NAME_PATTERN = re_compile(r"name:\s*([A-Za-z][A-Za-z0-9_]*)", IGNORECASE)
REQUIRED_VECTOR_CONFIG_FIELDS = VECTOR_CONFIG_INTEGER_FIELDS | VECTOR_CONFIG_TEXT_FIELDS

REQUIRED_IDENTITY_PROPERTIES = {
    ("SchemaRevision", "component"),
    ("GraphState", "name"),
    ("Source", "id"),
    ("SourceArtifact", "id"),
    ("Observation", "id"),
    ("Passage", "id"),
    ("ExtractionReceipt", "id"),
    ("AcquisitionReceipt", "id"),
    ("Proposition", "id"),
    ("Assertion", "id"),
    ("Entity", "canonical_id"),
    ("Predicate", "canonical_id"),
    ("SemanticDefinition", "id"),
    ("SemanticBinding", "id"),
}
REQUIRED_SOURCE_BASIS_INDEXES = {
    ("Source", "identity_namespace"),
    ("SourceArtifact", "artifact_locator_profile"),
    ("Observation", "event_key"),
    ("Passage", "passage_digest"),
}
REQUIRED_RELATIONSHIPS = {
    ("SourceArtifact", "FROM_SOURCE", "Source"),
    ("Observation", "FROM_SOURCE", "Source"),
    ("Passage", "FROM_BASIS", "SourceArtifact|Observation"),
    ("ExtractionReceipt", "SELECTS", "Passage"),
    ("ExtractionReceipt", "SELECTS_FROM", "Observation"),
    ("Assertion", "FROM_SOURCE", "Source"),
    ("Assertion", "FROM_BASIS", "SourceArtifact|Observation"),
    ("Assertion", "EXTRACTED_BY", "ExtractionReceipt"),
    ("Assertion", "ASSERTS", "Proposition"),
    ("Proposition", "USES_PREDICATE", "Predicate"),
    ("Proposition", "HAS_ARGUMENT", "SemanticBinding"),
    ("Proposition", "HAS_QUALIFICATION", "SemanticBinding"),
    ("Proposition", "HAS_CONTEXT", "SemanticBinding"),
    ("Proposition", "HAS_APPLICABILITY_SCOPE", "SemanticBinding"),
    ("Assertion", "HAS_QUALIFICATION", "SemanticBinding"),
    ("Assertion", "HAS_CONTEXT", "SemanticBinding"),
    ("SemanticBinding", "BINDS_ENTITY", "Entity"),
    ("SemanticBinding", "BINDS_PROPOSITION", "Proposition"),
    ("Proposition", "SUPPORTED_BY", "Assertion"),
    ("Proposition", "OPPOSED_BY", "Assertion"),
    ("Proposition", "CONTRADICTS", "Proposition"),
    ("SourceArtifact", "REVISES", "SourceArtifact"),
    ("Assertion", "SUPERSEDES", "Assertion"),
}
REQUIRED_TEXT_INDEXES = {("proposition_rendering", "Proposition", ("rendering",))}
REQUIRED_VECTOR_INDEXES = {
    (
        "proposition_embeddings",
        "Proposition",
        "embedding",
        "node",
        384,
        5000000,
        "cos",
        "f32",
        2,
    )
}


def packaged_schema():
    """Return Engram's schema file as installed with the package."""
    result = files("engram").joinpath("schema.cypher")
    return result


def parse_schema_text(text: str) -> tuple[list[str], list[str]]:
    """Parse canonical semicolon-terminated Cypher statements and active top-level line comments."""
    statements = []
    line_comments = []
    current = []
    state = "normal"
    position = 0
    while position < len(text):
        character = text[position]
        if state == "block_comment":
            if text.startswith("*/", position):
                state = "normal"
                position += 2
            else:
                position += 1
            continue
        if state in {"'", '"'}:
            current.append(character)
            if character == "\\":
                position += 1
                if position >= len(text):
                    raise ValueError("schema contains an unterminated string")
                current.append(text[position])
            elif character == state:
                state = "normal"
            position += 1
            continue
        if state == "`":
            current.append(character)
            if character == "`":
                if position + 1 < len(text) and text[position + 1] == "`":
                    current.append("`")
                    position += 2
                    continue
                state = "normal"
            position += 1
            continue
        if text.startswith("//", position):
            if current and current[-1] != " ":
                current.append(" ")
            comment_start = position
            position += 2
            while position < len(text) and text[position] not in "\r\n":
                position += 1
            if comment_start == 0 or text[comment_start - 1] in "\r\n":
                line_comments.append(text[comment_start:position])
            continue
        if text.startswith("/*", position):
            if current and current[-1] != " ":
                current.append(" ")
            state = "block_comment"
            position += 2
            continue
        if character.isspace() or character == "\u180e":
            if current and current[-1] != " ":
                current.append(" ")
            position += 1
            continue
        if character == ";":
            statement = "".join(current).strip()
            if statement:
                statements.append(statement)
            current = []
            position += 1
            continue
        if character in {'"', "'", "`"}:
            state = character
        current.append(character)
        position += 1
    if state == "block_comment":
        raise ValueError("schema contains an unterminated block comment")
    if state != "normal":
        raise ValueError("schema contains an unterminated quoted value")
    if "".join(current).strip():
        raise ValueError("schema contains an unterminated statement")
    if not statements:
        raise ValueError("schema contains no executable statements")
    if len(statements) != len(set(statements)):
        raise ValueError("schema contains a duplicated statement")
    result = (statements, line_comments)
    return result


def cypher_statements(text: str) -> list[str]:
    """Parse complete, canonical semicolon-terminated Cypher statements."""
    statements, _ = parse_schema_text(text)
    return statements


def vector_config(config_text: str) -> dict:
    """Parse one closed vector-index configuration map.

    The whole text must be comma-separated entries, each declared field once: an integer
    for dimension, capacity, and resize coefficient, a quoted string for metric and scalar kind.
    """
    values = {}
    position = 0
    separator = ","
    while separator == ",":
        match = VECTOR_CONFIG_ENTRY_PATTERN.match(config_text, position)
        if not match:
            raise ValueError("vector configuration must be a closed map of quoted fields and literal values")
        name = match.group("name")
        if name in values:
            raise ValueError(f"vector configuration duplicates {name}")
        value = match.group("value")
        quoted = value.startswith('"')
        if name in VECTOR_CONFIG_TEXT_FIELDS and quoted:
            values[name] = value[1:-1]
        elif name in VECTOR_CONFIG_INTEGER_FIELDS and not quoted:
            values[name] = int(value)
        else:
            raise ValueError(f"vector configuration field {name} is undeclared or has the wrong kind")
        position = match.end()
        separator = match.group("separator")
    if set(values) != REQUIRED_VECTOR_CONFIG_FIELDS:
        raise ValueError("vector configuration fields do not match the contract")
    return values


def normalized_vector_capacity(requested_capacity: int) -> int:
    """Return Memgraph's effective power-of-two vector capacity."""
    if isinstance(requested_capacity, bool) or not isinstance(requested_capacity, int):
        raise ValueError("vector capacity must be an integer")
    if requested_capacity <= 0:
        raise ValueError("vector capacity must be positive")
    result = 1 << (requested_capacity - 1).bit_length()
    return result


def schema_catalog(text: str) -> dict:
    """Parse one schema into a deterministic native catalog mapping."""
    catalog = {
        "ordinary_indexes": [],
        "text_indexes": [],
        "vector_indexes": [],
        "constraints": [],
        "relationships": [],
    }
    statements, line_comments = parse_schema_text(text)
    for statement in statements:
        normalized = statement
        match = ORDINARY_INDEX_PATTERN.fullmatch(normalized)
        if match:
            raw_properties = match.group("properties") or ""
            properties = tuple(value.strip() for value in raw_properties.split(",") if value.strip())
            catalog.get("ordinary_indexes", []).append(
                {
                    "index_type": "label+property" if properties else "label",
                    "label": match.group("label"),
                    "properties": properties,
                    "property": ",".join(properties),
                }
            )
            continue
        match = TEXT_INDEX_PATTERN.fullmatch(normalized)
        if match:
            catalog.get("text_indexes", []).append(
                {
                    "name": match.group("name"),
                    "label": match.group("label"),
                    "properties": tuple(value.strip() for value in match.group("properties").split(",")),
                }
            )
            continue
        match = VECTOR_INDEX_PATTERN.fullmatch(normalized)
        if match:
            config = vector_config(match.group("config"))
            catalog.get("vector_indexes", []).append(
                {
                    "name": match.group("name"),
                    "label": match.group("label"),
                    "property": match.group("property"),
                    "index_type": "edge" if match.group("edge") else "node",
                    "dimension": config.get("dimension", 0),
                    "requested_capacity": config.get("capacity", 0),
                    "effective_capacity": normalized_vector_capacity(config.get("capacity", 0)),
                    "metric": config.get("metric", ""),
                    "scalar_kind": config.get("scalar_kind", ""),
                    "resize_coefficient": config.get("resize_coefficient", 0),
                }
            )
            continue
        match = UNIQUE_CONSTRAINT_PATTERN.fullmatch(normalized)
        if match:
            catalog.get("constraints", []).append(
                {"constraint_type": "unique", "label": match.group("label"), "property": match.group("property")}
            )
            continue
        match = EXISTS_CONSTRAINT_PATTERN.fullmatch(normalized)
        if match:
            catalog.get("constraints", []).append(
                {"constraint_type": "exists", "label": match.group("label"), "property": match.group("property")}
            )
            continue
        raise ValueError(f"schema contains an unrecognized statement: {normalized[:120]}")
    relationships = []
    for comment in line_comments:
        match = RELATIONSHIP_PATTERN.fullmatch(comment)
        if match:
            relationships.append(
                {"origin": match.group("origin"), "relationship": match.group("relationship"), "target": match.group("target")}
            )
    catalog["relationships"] = relationships
    validate_catalog_uniqueness(catalog)
    return catalog


def validate_catalog_uniqueness(catalog: dict) -> None:
    """Reject duplicate physical definitions inside one parsed catalog."""
    for group in ("ordinary_indexes", "text_indexes", "vector_indexes", "constraints"):
        keys = catalog_keys(catalog, group)
        if len(keys) != len(catalog.get(group, [])):
            raise ValueError(f"schema catalog contains duplicate {group}")


def validate_schema_contract(text: str) -> dict:
    """Validate Engram's schema against the definitions recall depends on."""
    catalog = schema_catalog(text)
    indexed = catalog_keys(catalog, "ordinary_indexes")
    constraints = catalog_keys(catalog, "constraints")
    unique_properties = {
        (label, property_name) for constraint_type, label, property_name in constraints if constraint_type == "unique"
    }
    existence_properties = {
        (label, property_name) for constraint_type, label, property_name in constraints if constraint_type == "exists"
    }
    single_property_indexes = {
        (label, properties[0])
        for index_type, label, properties in indexed
        if index_type == "label+property" and len(properties) == 1
    }
    if unique_properties - existence_properties or unique_properties - single_property_indexes:
        raise ValueError("every unique identity requires an existence constraint and lookup index")
    if not REQUIRED_IDENTITY_PROPERTIES.issubset(unique_properties):
        raise ValueError("Engram schema is missing a required corrected identity")
    if not REQUIRED_SOURCE_BASIS_INDEXES.issubset(single_property_indexes):
        raise ValueError("Engram source-basis indexes do not match the v1 contract")

    admitted_labels = {label for label, _ in REQUIRED_IDENTITY_PROPERTIES}
    for group in ("ordinary_indexes", "constraints"):
        if any(value.get("label", "") not in admitted_labels for value in catalog.get(group, [])):
            raise ValueError("schema contains an unknown current label")
    # Memgraph has no implicit label index, so a label match without an indexed property scans every vertex.
    label_indexes = {label for index_type, label, properties in indexed if index_type == "label" and not properties}
    if admitted_labels - label_indexes:
        raise ValueError("every current label requires a label index")

    relationships = {
        (value.get("origin", ""), value.get("relationship", ""), value.get("target", ""))
        for value in catalog.get("relationships", [])
    }
    relationship_labels = {
        endpoint
        for value in catalog.get("relationships", [])
        for endpoint in [value.get("origin", "")] + [item.strip() for item in value.get("target", "").split("|")]
    }
    if not relationship_labels.issubset(admitted_labels):
        raise ValueError("schema contains an unknown relationship label")
    if not REQUIRED_RELATIONSHIPS.issubset(relationships):
        raise ValueError("Engram schema is missing a required corrected relationship")
    if catalog_keys(catalog, "text_indexes") != REQUIRED_TEXT_INDEXES:
        raise ValueError("Engram text index does not match its recall contract")

    vector_indexes = {
        (
            value.get("name", ""),
            value.get("label", ""),
            value.get("property", ""),
            value.get("index_type", ""),
            value.get("dimension", 0),
            value.get("requested_capacity", 0),
            value.get("metric", ""),
            value.get("scalar_kind", ""),
            value.get("resize_coefficient", 0),
        )
        for value in catalog.get("vector_indexes", [])
    }
    if vector_indexes != REQUIRED_VECTOR_INDEXES:
        raise ValueError("Engram vector catalog does not match its recall contract")
    return catalog


def catalog_properties(value: object) -> tuple[str, ...]:
    """Decode one property field from the exact Memgraph 3.9 catalog shape."""
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        result = tuple(str(item) for item in value)
        return result
    return ()


def live_catalog(index_rows: list[dict], constraint_rows: list[dict], vector_rows: list[dict]) -> dict:
    """Normalize Memgraph 3.9 SHOW results into the static catalog shape."""
    catalog = {"ordinary_indexes": [], "text_indexes": [], "vector_indexes": [], "constraints": [], "relationships": []}
    for row in index_rows:
        index_type = str(row.get("index type", "") or "")
        folded_type = index_type.strip().casefold()
        if "vector" in folded_type:
            continue
        properties = catalog_properties(row.get("property", ()))
        if "text" in folded_type and "edge" not in folded_type:
            name = str(row.get("name", "") or "")
            if not name:
                match = TEXT_INDEX_NAME_PATTERN.search(index_type)
                name = match.group(1) if match else ""
            catalog.get("text_indexes", []).append(
                {"name": name, "label": str(row.get("label", "") or ""), "properties": properties}
            )
        else:
            normalized_type = "label+property" if folded_type == "label+property (desc)" else folded_type
            catalog.get("ordinary_indexes", []).append(
                {
                    "index_type": normalized_type,
                    "label": str(row.get("label", "") or ""),
                    "properties": properties,
                    "property": ",".join(properties),
                }
            )
    for row in constraint_rows:
        constraint_type = str(row.get("constraint type", "") or "").casefold()
        # A composite uniqueness constraint is one definition; its sorted property names are joined by commas.
        properties = ",".join(sorted(catalog_properties(row.get("properties", ()))))
        catalog.get("constraints", []).append(
            {"constraint_type": constraint_type, "label": str(row.get("label", "") or ""), "property": properties}
        )
    for row in vector_rows:
        index_type = str(row.get("index_type", "") or "")
        catalog.get("vector_indexes", []).append(
            {
                "name": str(row.get("index_name", "") or ""),
                # Memgraph 3.15 writes the label with the colon of its Cypher form (":Proposition"); 3.9 writes the name alone.
                "label": str(row.get("label", "") or "").removeprefix(":"),
                "property": str(row.get("property", "") or ""),
                "index_type": "edge" if "edge" in index_type.casefold() else "node",
                "dimension": int(row.get("dimension", 0) or 0),
                "effective_capacity": int(row.get("capacity", 0) or 0),
                "metric": str(row.get("metric", "") or ""),
                "scalar_kind": str(row.get("scalar_kind", "") or ""),
            }
        )
    return catalog


def catalog_keys(catalog: dict, group: str) -> set[tuple]:
    """Return comparable immutable keys for one catalog group."""
    values = catalog.get(group, [])
    if group == "ordinary_indexes":
        result = {
            (
                value.get("index_type", "label+property" if value.get("property", "") else "label"),
                value.get("label", ""),
                tuple(value.get("properties", (value.get("property", ""),) if value.get("property", "") else ())),
            )
            for value in values
        }
        return result
    if group == "text_indexes":
        result = {(value.get("name", ""), value.get("label", ""), tuple(value.get("properties", ()))) for value in values}
        return result
    if group == "constraints":
        result = {(value.get("constraint_type", ""), value.get("label", ""), value.get("property", "")) for value in values}
        return result
    if group == "vector_indexes":
        result = {
            (
                value.get("name", ""),
                value.get("label", ""),
                value.get("property", ""),
                value.get("index_type", ""),
                value.get("dimension", 0),
                value.get("effective_capacity", 0),
                value.get("metric", ""),
                value.get("scalar_kind", ""),
            )
            for value in values
        }
        return result
    raise ValueError(f"catalog group is unsupported: {group}")


def compatibility_keys(catalog: dict, group: str) -> set[tuple]:
    """Return the keys a live graph must match for Engram's queries to work.

    A vector index's capacity and scalar kind size its storage; queries behave
    the same whatever they are, so they are left out.
    """
    if group != "vector_indexes":
        result = catalog_keys(catalog, group)
        return result
    result = {
        (
            value.get("name", ""),
            value.get("label", ""),
            value.get("property", ""),
            value.get("index_type", ""),
            value.get("dimension", 0),
            value.get("metric", ""),
        )
        for value in catalog.get(group, [])
    }
    return result


def compare_catalogs(expected: dict, actual: dict) -> dict:
    """Report what a live catalog lacks for compatibility; extra definitions are fine."""
    missing = {}
    for group in ("ordinary_indexes", "text_indexes", "constraints", "vector_indexes"):
        absent = compatibility_keys(expected, group) - compatibility_keys(actual, group)
        if absent:
            missing[group] = sorted(absent)
    result = {
        "valid": not missing,
        "missing": missing,
        "vector_fields_not_compared": ("requested_capacity", "effective_capacity", "scalar_kind", "resize_coefficient"),
    }
    return result


def read_live_catalog(connection) -> dict:
    """Read all live catalogs through the Engram connection."""
    ready = connection.execute("RETURN 1 AS ready")
    if not ready or ready[0].get("ready", 0) != 1:
        raise RuntimeError("Memgraph catalog connection is unavailable")
    result = live_catalog(
        connection.execute("SHOW INDEX INFO"),
        connection.execute("SHOW CONSTRAINT INFO"),
        connection.execute("SHOW VECTOR INDEX INFO"),
    )
    return result
