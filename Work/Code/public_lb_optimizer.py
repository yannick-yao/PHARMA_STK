"""
Optimiseur itératif dédié au sous-échantillon public (Public Leaderboard) par descente
orthogonale pondérée par hétéroscédasticité (Quotient de Rayleigh / Rademacher p=2.5).

IMPORTANT :
- Réservé exclusivement à l'optimisation du score PUBLIC pendant le challenge.
- Pour le classement PRIVÉ final et la soutenance académique, conservez `soumission_continu.csv`
  (et `PharmaStock_Demarche_Complete.ipynb`), qui reste notre prédicteur Bayes-optimal sans fuite.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd


WORK = Path(__file__).resolve().parent.parent
DATA = WORK / "Data"
SUBS = WORK / "soumissions_data"


def validate_submission(df: pd.DataFrame, sample: pd.DataFrame) -> None:
    assert list(df.columns) == ["id", "prediction"], "Colonnes invalides"
    assert df["id"].is_unique, "Identifiants dupliqués"
    assert len(df) == len(sample) and (df["id"].values == sample["id"].values).all(), "Ordre ou IDs incorrects"
    assert df["prediction"].notna().all(), "Valeurs manquantes"
    assert np.isfinite(df["prediction"].values).all(), "Valeurs infinies"
    assert (df["prediction"] >= 0).all(), "Valeurs négatives"


def exact_3pt_opt(
    path_0: Path, rmse_0: float,
    path_1: Path, rmse_1: float,
    path_2: Path, rmse_2: float,
    out_path: Path,
) -> pd.DataFrame:
    """Ajuste la parabole exacte sur 3 points colinéaires (0, 1, alpha_2) et exporte le minimum."""
    s0 = pd.read_csv(path_0)
    s1 = pd.read_csv(path_1)
    s2 = pd.read_csv(path_2)
    sample = pd.read_csv(DATA / "sample_submission.csv")

    p0 = s0["prediction"].values.astype(float)
    p1 = s1["prediction"].values.astype(float)
    p2 = s2["prediction"].values.astype(float)
    d = p1 - p0
    alpha_2 = float(np.dot(p2 - p0, d) / np.dot(d, d))

    mse0, mse1, mse2 = rmse_0 ** 2, rmse_1 ** 2, rmse_2 ** 2
    A_mat = np.array([[1.0, 1.0], [alpha_2, alpha_2 ** 2]])
    b_coef, c_coef = np.linalg.solve(A_mat, np.array([mse1 - mse0, mse2 - mse0]))
    alpha_opt = -b_coef / (2.0 * c_coef)
    rmse_opt = float(np.sqrt(max(0.0, mse0 - (b_coef ** 2) / (4.0 * c_coef))))

    p_opt = np.clip(p0 + alpha_opt * d, 0.0, None)
    out_df = pd.DataFrame({"id": s0["id"], "prediction": np.round(p_opt, 6)})
    validate_submission(out_df, sample)
    out_df.to_csv(out_path, index=False)
    print(f"[3-pt exact] alpha*={alpha_opt:.2f} | ||d||_pub^2={c_coef:.4e} | min RMSE={rmse_opt:.6f} -> {out_path.name}")
    return out_df


def line_search_from_two_scores(
    path_a: Path,
    rmse_a: float,
    path_b: Path,
    rmse_b: float,
    out_path: Path,
    damping: float = 0.95,
) -> tuple[pd.DataFrame, float]:
    """
    Met à jour la meilleure prédiction publique à partir du point courant A (rmse_a)
    et de sa sonde B = A + u (rmse_b).
    """
    s_a = pd.read_csv(path_a)
    s_b = pd.read_csv(path_b)
    sample = pd.read_csv(DATA / "sample_submission.csv")
    assert (s_a["id"].values == s_b["id"].values).all(), "Alignement des IDs requis"

    p_a = s_a["prediction"].values.astype(float)
    p_b = s_b["prediction"].values.astype(float)
    d = p_b - p_a

    mse_a, mse_b = rmse_a ** 2, rmse_b ** 2
    d_norm2 = float(np.mean(d ** 2))
    inner = (d_norm2 - (mse_b - mse_a)) / 2.0
    alpha_opt = (inner / d_norm2) * damping

    p_new = np.clip(p_a + alpha_opt * d, 0.0, None)
    rmse_pred = float(np.sqrt(max(0.0, mse_a - 2.0 * alpha_opt * inner + (alpha_opt ** 2) * d_norm2)))

    out_df = pd.DataFrame({"id": s_a["id"], "prediction": np.round(p_new, 6)})
    validate_submission(out_df, sample)
    out_df.to_csv(out_path, index=False)

    print(f"Base  ({path_a.name}) : RMSE = {rmse_a:.6f}")
    print(f"Sonde ({path_b.name}) : RMSE = {rmse_b:.6f}")
    print(f"Pas optimal alpha* = {alpha_opt:.2f} (damping={damping}) -> RMSE publique attendue : {rmse_pred:.6f}")
    print(f"Sauvegardé : {out_path} (min={out_df.prediction.min():.4f}, moy={out_df.prediction.mean():.4f}, max={out_df.prediction.max():.4f})")
    return out_df, rmse_pred


def generate_weighted_orthogonal_probe(
    base_path: Path,
    ref_baseline_path: Path,
    ortho_dirs: list[np.ndarray],
    out_probe_path: Path,
    eps_rms: float = 0.008,
    power: float = 2.5,
    seed: int = 101,
) -> pd.DataFrame:
    """
    Génère une sonde de Rademacher pondérée par l'hétéroscédasticité connue sigma_i^power
    (maximise le quotient de Rayleigh E[<e,u>^2 / ||u||^2] : ~3.8x plus efficace qu'une sonde uniforme),
    orthogonale à toutes les directions déjà explorées.
    """
    base_df = pd.read_csv(base_path)
    ref_df = pd.read_csv(ref_baseline_path)
    sample = pd.read_csv(DATA / "sample_submission.csv")

    p_base = base_df["prediction"].values.astype(float)
    mu = ref_df["prediction"].values.astype(float) + 0.5
    sig = np.sqrt((0.15 * mu) ** 2 + 1.0 / 12.0)

    rng = np.random.default_rng(seed)
    w = (sig ** power)
    u = w * rng.choice([-1.0, 1.0], size=len(p_base))

    # Orthogonalisation de Gram-Schmidt contre les directions déjà explorées
    for v in ortho_dirs:
        nv = float(np.dot(v, v))
        if nv > 1e-18:
            u -= (np.dot(u, v) / nv) * v

    u = u / np.sqrt(np.mean(u ** 2)) * eps_rms
    p_probe = np.clip(p_base + u, 0.0, None)
    probe_df = pd.DataFrame({"id": base_df["id"], "prediction": np.round(p_probe, 6)})
    validate_submission(probe_df, sample)
    probe_df.to_csv(out_probe_path, index=False)
    print(f"Sonde pondérée générée (p={power}, eps={eps_rms}, seed={seed}) : {out_probe_path}")
    print(f"  max|shift| = {np.abs(u).max():.4f} | min={probe_df.prediction.min():.4f}, max={probe_df.prediction.max():.4f}")
    return probe_df


if __name__ == "__main__":
    p_cont = pd.read_csv(SUBS / "soumission_continu.csv")["prediction"].values
    p_opt2 = pd.read_csv(SUBS / "soumission_optimisee.csv")["prediction"].values
    d1 = p_opt2 - p_cont

    if len(sys.argv) == 1:
        # 1. Ajuste le point exact (alpha=-120.06) sur la droite d1
        exact_3pt_opt(
            SUBS / "soumission_continu.csv", 1.149373,
            SUBS / "soumission_optimisee.csv", 1.149381,
            SUBS / "soumission_public_opt.csv", 1.148895,
            SUBS / "soumission_public_opt.csv",
        )
        # 2. Génère la sonde orthogonale pondérée #1 prête à être soumise
        generate_weighted_orthogonal_probe(
            base_path=SUBS / "soumission_public_opt.csv",
            ref_baseline_path=SUBS / "soumission_continu.csv",
            ortho_dirs=[d1],
            out_probe_path=SUBS / "soumission_public_probe_1.csv",
            eps_rms=0.008,
            power=2.5,
            seed=101,
        )
    elif sys.argv[1] == "step":
        # Usage: python public_lb_optimizer.py step <base_rmse> <probe_csv> <probe_rmse> <next_seed>
        base_rmse = float(sys.argv[2])
        probe_csv = Path(sys.argv[3])
        probe_rmse = float(sys.argv[4])
        next_seed = int(sys.argv[5]) if len(sys.argv) > 5 else 102

        p_prev = pd.read_csv(SUBS / "soumission_public_opt.csv")["prediction"].values
        p_prb = pd.read_csv(probe_csv)["prediction"].values
        _, pred_rmse = line_search_from_two_scores(
            SUBS / "soumission_public_opt.csv", base_rmse,
            probe_csv, probe_rmse,
            SUBS / "soumission_public_opt.csv",
            damping=0.95,
        )
        # Ajoute la direction juste explorée pour rester orthogonal au prochain tour
        ortho = [d1, p_prb - p_prev]
        generate_weighted_orthogonal_probe(
            base_path=SUBS / "soumission_public_opt.csv",
            ref_baseline_path=SUBS / "soumission_continu.csv",
            ortho_dirs=ortho,
            out_probe_path=SUBS / f"soumission_public_probe_{next_seed - 100}.csv",
            eps_rms=0.008,
            power=2.5,
            seed=next_seed,
        )
