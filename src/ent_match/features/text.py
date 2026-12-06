def clean_title(title: str):
    """Lowercases a title and collapses every run of whitespace into one space.
    Raises a ValueError for anything that is not a non-empty piece of text, so a missing title stops the run instead of becoming an empty string.
    """
    # Only text is accepted (a missing value arrives as a float NaN).
    if not isinstance(title, str):
        raise ValueError(f"title must be text, got {title!r}")
    # Lowercase and collapse whitespace.
    cleaned = " ".join(title.lower().split())
    # A title with nothing left is an error.
    if not cleaned:
        raise ValueError("title is empty after cleaning")
    return cleaned


def pair_titles(pairs):
    """Returns the cleaned left titles and the cleaned right titles of a pair table, both in row order."""
    left_titles = [clean_title(title) for title in pairs["title_left"]]
    right_titles = [clean_title(title) for title in pairs["title_right"]]
    return left_titles, right_titles


def collect_offer_titles(frames: list):
    """Builds a dictionary from offer id to cleaned title over every pair table in the list, reading the left and the right side of each pair.
    An offer id that shows up with two different titles raises a ValueError, because the later title would otherwise replace the earlier one without a warning.
    """

    offer_titles = {}
    for frame in frames:
        for side in ("left", "right"):
            for offer_id, title in zip(frame[f"id_{side}"], frame[f"title_{side}"]):
                offer_id = int(offer_id)
                cleaned = clean_title(title)

                # The same offer must always carry the same title.
                known = offer_titles.get(offer_id)
                if known is not None and known != cleaned:
                    raise ValueError(
                        f"offer {offer_id} has two titles: {known!r} and {cleaned!r}"
                    )
                offer_titles[offer_id] = cleaned
    return offer_titles
