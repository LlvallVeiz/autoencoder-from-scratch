"""CLI: train / eval / demo. Each command trains from scratch (seeded)."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from .data import make_dataset
from .evaluate import evaluate, interpolate_latent
from .model import Autoencoder
from .train import train

def build_and_train(args) -> tuple[Autoencoder, object, object, list[float]]:
    X_train, _ = make_dataset(args.n_train, seed=1)
    X_test, y_test = make_dataset(args.n_test, seed=2)
    model = Autoencoder(latent_dim=args.latent, seed=0)
    history = train(model, X_train, epochs=args.epochs, lr=args.lr,
                    mode=args.mode, seed=0, log_every=args.log_every)
    return model, X_train, (X_test, y_test), history

def _add_common(p):
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--latent", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--mode", choices=["denoising", "vanilla"],
                   default="denoising")
    p.add_argument("--n-train", type=int, default=1600)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--log-every", type=int, default=50)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autoencoder",
        description="Autoencoder from scratch (NumPy, manual backprop).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    _add_common(sub.add_parser("train", help="train and print loss curve summary"))
    _add_common(sub.add_parser("eval", help="train then held-out evaluation (JSON)"))
    p_demo = sub.add_parser("demo", help="train, evaluate, interpolation, preview")
    _add_common(p_demo)
    p_demo.add_argument("--preview", default="assets/preview.png")
    args = parser.parse_args(argv)
    model, X_train, (X_test, y_test), history = build_and_train(args)
    print(f"params={model.n_params} latent={model.latent_dim} "
          f"first_mse={history[0]:.6f} final_mse={history[-1]:.6f}")
    if args.cmd == "train":
        return 0
    metrics = evaluate(model, X_test)
    if args.cmd == "eval":
        print(json.dumps(metrics, indent=2))
        return 0
    other = next(i for i in range(len(y_test)) if y_test[i] != y_test[0])
    interp = interpolate_latent(model, X_test[0], X_test[other], steps=5)
    step_change = float(abs(interp[1:] - interp[:-1]).mean())
    print(f"held-out MSE={metrics['test_mse']:.6f} "
          f"PSNR={metrics['test_psnr_db']:.2f} dB")
    print(f"denoising: noisy MSE={metrics['noisy_mse']:.6f} -> "
          f"denoised MSE={metrics['denoised_mse']:.6f} "
          f"({metrics['denoising_improvement_pct']:.1f}% better)")
    print(f"anomaly MSE: normal={metrics['anomaly_normal_mse']:.6f} "
          f"random={metrics['anomaly_random_mse']:.6f} "
          f"({metrics['anomaly_ratio_random']:.1f}x) "
          f"shuffled={metrics['anomaly_shuffled_mse']:.6f}")
    print(f"latent interpolation: 5 steps, mean |delta| per step={step_change:.4f}")
    out = Path(args.preview)
    out.parent.mkdir(parents=True, exist_ok=True)
    from .visualize import preview_figure
    preview_figure(str(out), model, X_test, history, metrics)
    print(f"preview written to {out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
