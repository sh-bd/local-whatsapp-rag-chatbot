from src.keyword_search import KeywordIndex, stem, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("When is Salma's PRESENTATION?") == ["salma", "presentation"]


def test_stem_matches_word_forms():
    assert stem("papers") == stem("paper")
    assert stem("accepted") == stem("accept")
    assert stem("bus") == "bus"  # short words stay intact


def test_tokenize_keeps_bangla_and_numbers():
    assert tokenize("৬৪০০ taka laglo 6400") == ["৬৪০০", "taka", "laglo", "6400"]


def test_rare_word_scores_higher_than_common_word():
    index = KeywordIndex(["karim overleaf", "karim hi", "karim bye", "karim ok"])
    assert index.rarity("overleaf") > index.rarity("karim")


def test_search_finds_matching_chunk_first():
    index = KeywordIndex(["bus tickets bought", "hotel booked", "sunscreen and speaker"])
    assert index.search("who bought the tickets?", k=3) == [0]


def test_words_in_most_chunks_are_ignored():
    # "karim" is in every chunk, so it alone must not match anything (chat big enough to tell)
    index = KeywordIndex([f"karim message {i}" for i in range(12)])
    assert index.search("karim", k=3) == []


def test_no_match_gives_empty_list():
    index = KeywordIndex(["hello world"])
    assert index.search("chocolate cake", k=3) == []


def test_empty_index():
    assert KeywordIndex([]).search("anything", k=3) == []


def test_bangla_words_stay_whole():
    assert tokenize("আমি বাংলায় কথা বলি") == ["আমি", "বাংলায়", "কথা", "বলি"]


def test_stemmer_joins_common_word_forms():
    pairs = [("leave", "leaving"), ("leave", "leaves"), ("plan", "planned"), ("price", "prices"),
             ("class", "classes"), ("bus", "buses"), ("ticket", "tickets")]
    for a, b in pairs:
        assert stem(a) == stem(b), (a, b)


def test_contractions_do_not_leave_junk_words():
    assert tokenize("I didn't go") == ["go"]


def test_keyword_search_works_in_tiny_chats():
    # With 1-2 chunks every word is "in most chunks"; the filter must not switch search off
    index = KeywordIndex(["Rahim guesthouse is 2500 per night"])
    assert index.search("guesthouse price", k=5) == [0]


def test_chunks_without_words_do_not_crash():
    assert KeywordIndex(["the", "is"]).search("hello", k=5) == []


def test_equal_scores_keep_chat_order():
    index = KeywordIndex(["bus a", "bus b", "x", "y"])
    assert index.search("bus", k=2) == [0, 1]


def test_numbers_are_not_stemmed():
    assert stem("6400") == "6400"
    assert stem("2500") == "2500"


def test_stemmer_handles_plural_ing_and_eed():
    assert stem("meetings") == stem("meeting") == stem("meet")
    assert stem("bookings") == stem("booking")
    assert stem("speeds") == stem("speed")
    assert stem("needs") == stem("needed") == stem("need")


def test_zero_width_joiners_do_not_split_bangla_words():
    joined = "কর\N{ZERO WIDTH NON-JOINER}ছি"
    assert tokenize(joined) == ["করছি"]


def test_stemmer_handles_eed_past_tense():
    assert stem("agreed") == stem("agree") == stem("agreeing")
    assert stem("freed") == stem("free")


def test_both_ways_to_store_a_bangla_letter_are_the_same_word():
    assert tokenize("\u09df") == tokenize("\u09af\u09bc")
