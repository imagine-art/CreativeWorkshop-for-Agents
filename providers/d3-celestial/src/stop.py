class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix
