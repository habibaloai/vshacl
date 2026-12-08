from decimal import Decimal

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef, namespace
from rdflib.namespace import RDF

from pyshacl import validate
from pyshacl.consts import MM, SH
from pyshacl.constraints.multimodal import depicts, scoring
from pyshacl.errors import ConstraintLoadError

EX = Namespace("https://example.org/")
DESCRIPTION = "a photo of a bridge"


@pytest.fixture
def data_graph():
    return Graph().add((EX.A, RDF.type, EX.Bridge))


@pytest.fixture
def shapes_graph():
    return Graph().parse(
        data="""
        @prefix ex: <https://example.org/> .
        @prefix sh: <http://www.w3.org/ns/shacl#> .
        @prefix mm: <https://example.org/vshacl#> .

        ex:BridgeShape a sh:NodeShape ;
            sh:targetClass ex:Bridge ;
            sh:property ex:BridgeImageShape .

        ex:BridgeImageShape a sh:PropertyShape ;
            sh:path ex:image ;
            sh:minCount 1 ;
            sh:nodeKind sh:IRI ;
            mm:depicts "a photo of a bridge" ;
            mm:threshold 0.5 .
        """,
        format="turtle",
    )


@pytest.fixture
def forbid_scoring(monkeypatch):
    def unexpected_call(*args):
        pytest.fail(f"Scorer was called with {args!r}")

    monkeypatch.setattr(depicts, "score_image", unexpected_call)


def assert_depicts_results(report, expected_scores):
    results = list(report.subjects(SH.sourceConstraintComponent, MM.DepictsConstraintComponent))
    assert len(results) == len(expected_scores)
    assert {report.value(result, SH.value) for result in results} == expected_scores.keys()
    for result in results:
        image = report.value(result, SH.value)
        assert report.value(result, SH.focusNode) == EX.A
        assert report.value(result, SH.resultPath) == EX.image
        assert report.value(result, SH.sourceShape) == EX.BridgeImageShape
        assert report.value(result, SH.resultSeverity) == SH.Violation
        assert isinstance(report.value(result, MM.score).value, float)
        assert report.value(result, MM.score).value == expected_scores[image]
        assert isinstance(report.value(result, MM.threshold).value, float)
        assert report.value(result, MM.threshold).value == 0.5


def test_depicts_reports_one_image_below_threshold(data_graph, shapes_graph, monkeypatch):
    image = EX["banana.jpg"]
    data_graph.add((EX.A, EX.image, image))
    monkeypatch.setattr(depicts, "score_image", lambda iri, description: 0.0)

    conforms, report, _ = validate(data_graph, shacl_graph=shapes_graph)

    assert conforms is False
    assert_depicts_results(report, {image: 0.0})
    result = report.value(predicate=SH.sourceConstraintComponent, object=MM.DepictsConstraintComponent)
    assert "score 0.0 is below threshold 0.5" in str(report.value(result, SH.resultMessage))
    assert report.value(result, MM.processingError) is None


@pytest.mark.parametrize(
    ("label", "prompt"),
    [("bridge", "a photo of a bridge."), ("  accordion  ", "a photo of an accordion.")],
)
def test_depicts_photo_template_scores_the_rendered_label(data_graph, shapes_graph, monkeypatch, label, prompt):
    image = EX["bridge.jpg"]
    data_graph.add((EX.A, EX.image, image))
    shapes_graph.set((EX.BridgeImageShape, MM.depicts, Literal(label)))
    shapes_graph.add((EX.BridgeImageShape, MM.promptTemplate, MM.PhotoOf))

    def score_image(iri, rendered_prompt):
        assert iri == str(image)
        assert rendered_prompt == prompt
        return 0.25

    monkeypatch.setattr(depicts, "score_image", score_image)
    conforms, report, _ = validate(data_graph, shacl_graph=shapes_graph)

    assert conforms is False
    assert_depicts_results(report, {image: 0.25})
    result = report.value(predicate=SH.sourceConstraintComponent, object=MM.DepictsConstraintComponent)
    message = str(report.value(result, SH.resultMessage))
    assert f"for {label!r}" in message
    assert f"Scored prompt: {prompt!r}" in message


def test_depicts_photo_template_requires_a_non_blank_label(data_graph, shapes_graph, forbid_scoring):
    data_graph.add((EX.A, EX.image, EX["bridge.jpg"]))
    shapes_graph.set((EX.BridgeImageShape, MM.depicts, Literal("  ")))
    shapes_graph.add((EX.BridgeImageShape, MM.promptTemplate, MM.PhotoOf))

    with pytest.raises(ConstraintLoadError, match="non-blank label"):
        validate(data_graph, shacl_graph=shapes_graph)


@pytest.mark.parametrize("score", [0.25, 0.75])
def test_depicts_reports_load_error_and_scores_readable_image(data_graph, shapes_graph, tmp_path, monkeypatch, score):
    pillow = pytest.importorskip("PIL.Image")
    path = tmp_path / "bridge.png"
    with pillow.new("L", (2, 3), 70) as image:
        image.save(path)
    readable = URIRef(path.as_uri())
    missing = URIRef((tmp_path / "missing.png").as_uri())
    data_graph.add((EX.A, EX.image, readable))
    data_graph.add((EX.A, EX.image, missing))
    descriptions = []

    def clip_similarity(image, description):
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (70, 70, 70)
        descriptions.append(description)
        return score

    monkeypatch.setattr(scoring, "clip_similarity", clip_similarity)

    conforms, report, _ = validate(data_graph, shacl_graph=shapes_graph)

    assert conforms is False
    assert descriptions == [DESCRIPTION]
    results = {
        report.value(result, SH.value): result
        for result in report.subjects(SH.sourceConstraintComponent, MM.DepictsConstraintComponent)
    }
    assert results.keys() == ({missing, readable} if score < 0.5 else {missing})
    load_error = results[missing]
    assert report.value(load_error, SH.focusNode) == EX.A
    assert report.value(load_error, SH.resultPath) == EX.image
    assert report.value(load_error, SH.sourceShape) == EX.BridgeImageShape
    assert report.value(load_error, SH.resultSeverity) == SH.Violation
    assert report.value(load_error, MM.processingError) == Literal(True)
    assert report.value(load_error, MM.score) is None
    assert "Image could not be evaluated" in str(report.value(load_error, SH.resultMessage))
    if score < 0.5:
        assert report.value(results[readable], MM.score) == Literal(score)
        assert report.value(results[readable], MM.processingError) is None


def test_depicts_propagates_model_failure(data_graph, shapes_graph, monkeypatch):
    data_graph.add((EX.A, EX.image, EX["bridge.jpg"]))

    def fail_scoring(iri, description):
        raise RuntimeError("CLIP failed")

    monkeypatch.setattr(depicts, "score_image", fail_scoring)

    with pytest.raises(RuntimeError, match="CLIP failed"):
        validate(data_graph, shacl_graph=shapes_graph)


@pytest.mark.parametrize("scores", [(0.5,), (1.0,), (-1.0, 0.25), (0.75, 0.25)])
def test_depicts_compares_each_image_to_threshold(data_graph, shapes_graph, monkeypatch, scores):
    image_scores = {EX[f"image-{index}.jpg"]: score for index, score in enumerate(scores)}
    for image in image_scores:
        data_graph.add((EX.A, EX.image, image))
    scores_by_iri = {str(image): score for image, score in image_scores.items()}
    calls = []

    def score_image(image_iri, description):
        calls.append((image_iri, description))
        assert type(image_iri) is str
        return scores_by_iri[image_iri]

    monkeypatch.setattr(depicts, "score_image", score_image)

    conforms, report, _ = validate(data_graph, shacl_graph=shapes_graph)

    expected_scores = {image: score for image, score in image_scores.items() if score < 0.5}
    assert conforms is (not expected_scores)
    assert_depicts_results(report, expected_scores)
    assert sorted(calls) == sorted((iri, DESCRIPTION) for iri in scores_by_iri)


@pytest.mark.parametrize(
    ("value", "component"),
    [
        (Literal(str(EX["bridge.jpg"])), SH.NodeKindConstraintComponent),
        (BNode(), SH.NodeKindConstraintComponent),
        (None, SH.MinCountConstraintComponent),
    ],
)
def test_depicts_leaves_structural_checks_to_shacl(data_graph, shapes_graph, forbid_scoring, value, component):
    if value is not None:
        data_graph.add((EX.A, EX.image, value))

    conforms, report, _ = validate(data_graph, shacl_graph=shapes_graph)

    assert conforms is False
    assert_depicts_results(report, {})
    (result,) = report.subjects(SH.sourceConstraintComponent, component)
    assert report.value(result, SH.focusNode) == EX.A
    assert report.value(result, SH.resultPath) == EX.image
    assert report.value(result, SH.value) == value


def test_threshold_alone_does_not_activate_depicts(data_graph, shapes_graph, forbid_scoring):
    data_graph.add((EX.A, EX.image, EX["bridge.jpg"]))
    shapes_graph.remove((EX.BridgeImageShape, MM.depicts, None))

    conforms, report, _ = validate(data_graph, shacl_graph=shapes_graph)

    assert conforms is True
    assert_depicts_results(report, {})


@pytest.mark.parametrize(
    ("parameter", "values"),
    [
        (MM.depicts, (Literal(DESCRIPTION), Literal("a different description"))),
        (MM.depicts, (EX.Bridge,)),
        (MM.depicts, (Literal(10),)),
        (MM.depicts, (Literal(DESCRIPTION, lang="en"),)),
        (MM.threshold, ()),
        (MM.threshold, (Literal(0.5), Literal(0.75))),
        (MM.threshold, (EX.Threshold,)),
        (MM.threshold, (Literal("0.5"),)),
        (MM.threshold, (Literal(True),)),
        (MM.threshold, (Literal(float("nan")),)),
        (MM.threshold, (Literal(float("inf")),)),
        (MM.threshold, (Literal(-1.01),)),
        (MM.threshold, (Literal(1.01),)),
        (MM.promptTemplate, (Literal("PhotoOf"),)),
        (MM.promptTemplate, (MM.PhotoOf, MM.UnknownTemplate)),
    ],
)
def test_depicts_rejects_invalid_parameters(data_graph, shapes_graph, forbid_scoring, parameter, values):
    data_graph.add((EX.A, EX.image, EX["bridge.jpg"]))
    shapes_graph.remove((EX.BridgeImageShape, parameter, None))
    for value in values:
        shapes_graph.add((EX.BridgeImageShape, parameter, value))

    with pytest.raises(ConstraintLoadError, match=f"mm:{parameter.split('#')[-1]}"):
        validate(data_graph, shacl_graph=shapes_graph)


def test_depicts_requires_property_shape(data_graph, shapes_graph, forbid_scoring):
    shapes_graph.remove((EX.BridgeShape, SH.property, EX.BridgeImageShape))
    shapes_graph.add((EX.BridgeShape, MM.depicts, Literal(DESCRIPTION)))
    shapes_graph.add((EX.BridgeShape, MM.threshold, Literal(0.5)))

    with pytest.raises(ConstraintLoadError, match="mm:depicts requires a property shape"):
        validate(data_graph, shacl_graph=shapes_graph)


@pytest.mark.parametrize("threshold", [Literal(-1), Literal(Decimal("0.5")), Literal(1.0)])
def test_depicts_accepts_xsd_string_and_numeric_thresholds(data_graph, shapes_graph, monkeypatch, threshold):
    data_graph.add((EX.A, EX.image, EX["bridge.jpg"]))
    shapes_graph.set((EX.BridgeImageShape, MM.depicts, Literal(DESCRIPTION, datatype=namespace.XSD.string)))
    shapes_graph.set((EX.BridgeImageShape, MM.threshold, threshold))
    monkeypatch.setattr(depicts, "score_image", lambda iri, description: 1.0)

    conforms, report, _ = validate(data_graph, shacl_graph=shapes_graph)

    assert conforms is True
    assert_depicts_results(report, {})


@pytest.mark.parametrize(
    "score",
    [float("nan"), float("inf"), float("-inf"), -1.01, 1.01, 1, True, "0.5", Decimal("0.5"), None],
)
def test_depicts_rejects_invalid_scores(data_graph, shapes_graph, monkeypatch, score):
    data_graph.add((EX.A, EX.image, EX["bridge.jpg"]))
    monkeypatch.setattr(depicts, "score_image", lambda iri, description: score)

    with pytest.raises(ValueError, match="mm:depicts scorer must return a finite float between -1 and 1"):
        validate(data_graph, shacl_graph=shapes_graph)
