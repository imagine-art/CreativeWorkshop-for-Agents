class Stop(Exception):
    """A problem the person can solve, with what to do about it."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix
