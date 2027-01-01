class Stop(Exception):
    """The map cannot be drawn like this; says why and what to do instead."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix
