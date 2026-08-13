from benchmark_swissdial import edit_distance, normalized_words


def test_normalized_words_ignores_case_and_punctuation():
    assert normalized_words("Grüezi, SCHWEIZ!") == ["grüezi", "schweiz"]


def test_edit_distance_counts_word_operations():
    assert edit_distance(["die", "schweizer"], ["der", "schweizer"]) == 1
    assert edit_distance(["blair", "hatte"], ["blair", "hatte", "sich"]) == 1
