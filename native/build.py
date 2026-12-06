"""python -m native.build  -> builds C, C++ and Rust components."""
from . import build
if __name__ == "__main__":
    print(build(verbose=True))
