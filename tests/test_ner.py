from src.geospatial.ner import classify_place_type, extract_locations


def test_extract_locations_basic_city():
    locs = extract_locations("Evacuations ordered near Flagstaff, Arizona as wildfire spreads")
    names = [loc["raw_text"] for loc in locs]
    assert any("Flagstaff" in n for n in names)


def test_known_limitation_bare_placename_without_context_may_be_missed():
    # Documented NER failure mode (see docs/error_analysis.md): en_core_web_sm sometimes tags a
    # bare, low-context place name as ORG rather than GPE/LOC, so it is dropped by extract_locations.
    # This test pins the current (imperfect) behavior so a spaCy/model upgrade that fixes it is
    # noticed, rather than silently masked by a looser assertion.
    locs = extract_locations("Seeing heavy smoke near Flagstaff this morning, sky is orange")
    names = [loc["raw_text"] for loc in locs]
    assert "Flagstaff" not in names


def test_extract_locations_no_location():
    locs = extract_locations("this is scary, hope everyone is safe out there")
    # should not crash and may legitimately return zero locations
    assert isinstance(locs, list)


def test_extract_locations_deduplicates():
    locs = extract_locations("Flagstaff is on fire. Flagstaff evacuations started.")
    names = [loc["raw_text"].lower() for loc in locs]
    assert names.count("flagstaff") <= 1


def test_classify_place_type_state():
    assert classify_place_type("California") == "state"


def test_classify_place_type_county():
    assert classify_place_type("Los Angeles County") == "county"


def test_classify_place_type_forest():
    assert classify_place_type("Angeles National Forest") == "park_or_forest"


def test_classify_place_type_landmark():
    assert classify_place_type("Bear Ridge") == "landmark"


def test_classify_place_type_default_city():
    assert classify_place_type("Flagstaff") == "city"


def test_gazetteer_fallback_catches_what_spacy_misses():
    # spaCy alone misses "Flagstaff" here (see the known-limitation test above); the gazetteer
    # fallback should recover it as long as it's provided.
    gazetteer = [("Flagstaff", "city")]
    locs = extract_locations("Seeing heavy smoke near Flagstaff this morning, sky is orange", gazetteer=gazetteer)
    names = [loc["raw_text"] for loc in locs]
    assert "Flagstaff" in names


def test_gazetteer_fallback_does_not_duplicate_spacy_hit():
    gazetteer = [("Flagstaff", "city")]
    locs = extract_locations("Evacuations ordered near Flagstaff, Arizona as wildfire spreads", gazetteer=gazetteer)
    names_lower = [loc["raw_text"].lower() for loc in locs]
    assert names_lower.count("flagstaff") == 1


def test_gazetteer_fallback_respects_word_boundaries():
    # "Bend" should not match inside "Bendover" or similar -- word-boundary regex required
    gazetteer = [("Bend", "city")]
    locs = extract_locations("I was bending over to tie my shoe", gazetteer=gazetteer)
    names = [loc["raw_text"] for loc in locs]
    assert "Bend" not in names


def test_gazetteer_none_behaves_like_no_gazetteer():
    locs_default = extract_locations("just a random sentence with no places")
    locs_explicit_none = extract_locations("just a random sentence with no places", gazetteer=None)
    assert locs_default == locs_explicit_none
