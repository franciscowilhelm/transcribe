from benchmark_swissdial import edit_distance, normalized_words


def test_normalized_words_ignores_case_and_punctuation():
    assert normalized_words("Grüezi, SCHWEIZ!") == ["grüezi", "schweiz"]


def test_edit_distance_counts_word_operations():
    assert edit_distance(["die", "schweizer"], ["der", "schweizer"]) == 1
    assert edit_distance(["blair", "hatte"], ["blair", "hatte", "sich"]) == 1


def test_load_samples_reads_bundled_manifest():
    from pathlib import Path

    from benchmark_swissdial import SAMPLES_DIR, load_samples

    samples = load_samples(SAMPLES_DIR)
    # 79 clips, 4 of which have no Standard German reference.
    assert len(samples) == 75
    assert all(Path(sample["audio"]).is_file() for sample in samples)
    assert all(sample["reference"].strip() for sample in samples)
