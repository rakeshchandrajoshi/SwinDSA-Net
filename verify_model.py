import json

from swindsa.config import Config
from swindsa.model import build_swindsa_net
from swindsa.complexity import verify_complexity


def main():
    cfg = Config()
    model = build_swindsa_net(cfg)
    result = verify_complexity(model, cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
