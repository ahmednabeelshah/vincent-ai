"""Start in a fresh process so native admission runs before numerical imports."""
from experiments.v9b_engine.resources import enter

if __name__ == "__main__":
    enter(threads=1)
    from .cli import main
    main()
