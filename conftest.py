import pytest

def pytest_addoption(parser):
    parser.addoption(
        "--seed",
        action="store",
        type=int,
        default=None,
        help="Random seed. None means to explicit seed"
    )
    
@pytest.fixture(scope="session", autouse=True)
def set_random_seed(request):

    seed = request.config.getoption("--seed")
    print(f"\n[Fixture] set_random_seed called: seed={seed}")

    if seed is not None:
        from common.reproducibility import seed_everything
        seed_everything(seed)

    yield

    print("[Fixture] set_random_seed finished")