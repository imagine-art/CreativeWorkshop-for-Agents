class Stop(Exception):
    """These slides cannot be made; says why and what to do instead."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix
