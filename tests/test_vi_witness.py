"""What the multilingual recognizer reveals about accents."""

from vsf_core.vi_witness import heard_letters, support


def test_letters_that_were_left_out_are_noticed():
    assert heard_letters("lưỡi", "lưi") == ["l", "ư", "", "i"]
    assert heard_letters("kiếm", "kim") == ["k", "i", "", "m"]
    assert heard_letters("thúi", "thôi") == ["t", "h", "ô", "i"]


def test_letter_that_it_knows_speaks_for_itself():
    for right, wrong in (("chinh", "chính"), ("vâng", "văng"), ("gì", "gi"), ("thôi", "thúi")):
        assert support(right, heard_letters(right, right)) > support(wrong, heard_letters(right, right)) + 1


def test_letter_that_it_does_not_know_is_no_evidence():
    heard = heard_letters("lười", "lưi")
    assert abs(support("lười", heard) - support("lưỡi", heard)) < 1
    assert abs(support("chỉ", heard_letters("chỉ", "chi")) - support("chi", heard_letters("chỉ", "chi"))) < 1
