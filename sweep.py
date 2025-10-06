import itertools, json, subprocess, sys, re, time, pathlib, random

ROOT = pathlib.Path(__file__).parent
PY   = sys.executable
MAIN = str(ROOT / "main.py")

# 실험 공간(원하시는 값으로 추가/수정)
SPACE = {
    "model":      ["mlp", "cnn_deep", "resnet1d50"],
    "lr":         [1e-3, 5e-4, 1e-4],
    "batch_size": [2048],
    "epochs":     [10],
}

ACC_PATTERNS = [
    re.compile(r"test_acc\s*[=:]\s*([0-9]*\.?[0-9]+)"),
    re.compile(r"TEST\s*ACC\s*[=:]\s*([0-9]*\.?[0-9]+)"),
]

def parse_test_acc(text: str):
    for pat in ACC_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                return float(m.group(1))
            except:
                pass
    return None

def run_once(args):
    cmd = [PY, MAIN] + args
    p = subprocess.run(cmd, text=True, capture_output=True)
    out, err = p.stdout, p.stderr
    acc = parse_test_acc(out) or parse_test_acc(err)
    return out, err, p.returncode, acc

def grid(items_dict):
    keys = list(items_dict.keys())
    for values in itertools.product(*[items_dict[k] for k in keys]):
        yield dict(zip(keys, values))

def main():
    trials = 0
    best = {"acc": -1.0, "params": None, "log": ""}

    outdir = ROOT / "outputs"
    outdir.mkdir(exist_ok=True)

    for cfg in grid(SPACE):
        trials += 1
        args = [
            "--dataset", "dryad",
            "--input_field", "X",
            "--preprocess", "raw",
            "--snr_split", "none",
            "--model", cfg["model"],
            "--epochs", str(cfg["epochs"]),
            "--batch_size", str(cfg["batch_size"]),
            "--lr", str(cfg["lr"]),
        ]
        print(f"\n=== Trial {trials} :: {cfg} ===")
        out, err, code, acc = run_once(args)
        # Save per-trial logs for post-mortem
        try:
            (outdir / f"log_trial_{trials}.txt").write_text(out + "\n\n[stderr]\n" + err, encoding="utf-8")
        except Exception as e:
            print(f"[WARN] failed to write trial log: {e}")

        if code != 0:
            print("[WARN] run failed (skip). stderr:")
            print(err)
            continue
        print("[INFO] run ok. parsed test_acc:", acc)
        if acc is not None and acc > best["acc"]:
            best = {"acc": acc, "params": cfg, "log": out}
    (outdir / "best.json").write_text(
        json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n== Best ==")
    print(json.dumps(best, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
