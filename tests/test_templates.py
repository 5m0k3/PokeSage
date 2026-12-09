

def test_abstain_rows_use_invented_games_only_and_abstain():
    """R4 C1: the games are made up (none is a real title), and the answer says it does not know."""
    import random

    from pokesage.synth import templates
    real = ("Red", "Blue", "Gold", "Silver", "Ruby", "Sapphire", "Emerald", "Diamond", "Pearl", "Platinum", "Black", "White",
            "Sword", "Shield", "Scarlet", "Violet", "Legends", "Sun", "Moon", "Crystal", "Yellow", "Fire", "Leaf", "X", "Y")
    for g in templates.INVENTED_GAMES:
        assert not set(g.split()[1:]) & set(real), g
    qs = templates.abstain_rows(random.Random(1), 20)
    assert len(qs) == 20 and all(any(g in q for g in templates.INVENTED_GAMES) for q, _ in qs)
    assert all("don't know of a game" in a for _, a in qs)
