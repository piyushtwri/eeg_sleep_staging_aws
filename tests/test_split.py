from sleepstage.dataset import subject_split


def test_split_is_subject_disjoint_and_deterministic():
    subjects = list(range(78)) * 2  # two nights per subject
    s1, s2 = subject_split(subjects), subject_split(subjects)
    assert s1 == s2
    sets = [set(s1.train), set(s1.val), set(s1.test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sets[0] | sets[1] | sets[2] == set(range(78))
