def fetch_rows(path):
    """Read rows from path."""
    with open(path) as fh:
        return [line for line in fh.read().splitlines() if line.strip()]
