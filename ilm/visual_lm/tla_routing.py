"""Choose the translation model by the visible words in a nearest training example."""


def selective_route(source, template):
    """Route by identical pictured words at either end, counting each position once."""
    source = tuple(w for w in source if w)
    template = tuple(w for w in template if w)
    length = min(len(source), len(template))
    prefix = 0
    while prefix < length and source[prefix] == template[prefix]:
        prefix += 1
    suffix = 0
    while suffix < length - prefix and source[-1 - suffix] == template[-1 - suffix]:
        suffix += 1
    fixed = prefix + suffix
    longest = max(len(source), len(template))
    student = fixed >= 2 and 4 * fixed >= 3 * longest and longest - fixed <= 1
    return dict(
        branch="learned" if student else "qwen",
        prefix=prefix,
        suffix=suffix,
        query_words=len(source),
        template_words=len(template),
    )
