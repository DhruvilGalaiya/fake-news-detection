from verilens.data.build import compose
from verilens.data.leakage import has_leak_marker, scrub
from verilens.data.sources.fresh import normalise_rating
from verilens.features.clean import clean_for_tfidf, split_sentences
from verilens.features.stylometry import STYLE_COLUMNS, clickbait_score, manipulation_score, style_features


def test_scrub_removes_wire_datelines_and_boilerplate():
    t = "WASHINGTON (Reuters) - The Senate passed the bill on Tuesday. Featured image via Getty Images"
    out = scrub(t)
    assert "Reuters" not in out and "Featured image" not in out and "Getty" not in out
    assert out.startswith("The Senate passed")
    assert not has_leak_marker(out)


def test_scrub_handles_multi_city_and_urls():
    out = scrub("LONDON/PARIS (Reuters) - Talks resumed. See https://example.com @someone pic.twitter.com/abc")
    assert out == "Talks resumed. See"


def test_compose_title_and_text():
    assert compose("Big news", "Body text here.") == "Big news. Body text here."
    assert compose("Already?", "Body") == "Already? Body"
    assert compose("Same start", "Same start of the body") == "Same start of the body"


def test_rating_normalisation():
    assert normalise_rating("False") == 0
    assert normalise_rating("Pants on Fire!") == 0
    assert normalise_rating("Mostly True") == 1
    assert normalise_rating("Half True") is None
    assert normalise_rating("Missing context") == 0
    assert normalise_rating("") is None


def test_clean_for_tfidf_keeps_negations():
    assert "not" in clean_for_tfidf("This is NOT true!", remove_stopwords=True).split()


def test_sentence_split():
    assert len(split_sentences("One sentence here. Another one follows! Third?")) == 3


def test_style_features_and_scores():
    f = style_features("Officials said the report was published on Monday, according to the ministry.", "Report published")
    assert set(STYLE_COLUMNS) == set(f)
    bait = style_features("You won't believe what happens next!!! SHOCKING truth they don't want you to know!!!",
                          "SHOCKING: You won't believe this!!!")
    assert clickbait_score(bait) > clickbait_score(f)
    assert manipulation_score(bait) > manipulation_score(f)
