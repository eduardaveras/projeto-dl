"""
Progresso dos treinos noturnos (Grad-CAM e curva de escassez nas gatas).

Uso (da raiz do projeto):
    venv/bin/python src/progresso.py           # mostra uma vez
    venv/bin/python src/progresso.py --watch   # atualiza a cada minuto (Ctrl+C para sair)

Só lê o que os scripts já salvaram; não interfere no treino.
"""
import subprocess
import sys
import time
from datetime import datetime

import pandas as pd

from gatinhas_k import KS, SEEDS
from gradcam import CONFIGS
from models import BACKBONES, REGIMES
from train import CHECKPOINTS, RESULTS

N_SESSIONS = 6
LOG = RESULTS / "gatinhas_k" / "noturno.log"
# Fração do tempo de um treino com todas as fotos: com k pequeno o lote é menor e cada passo
# é mais rápido; a partir de k=5 o lote já tem ~16 fotos (medido antes de rodar).
K_FACTOR = {1: 0.35, 2: 0.5, 3: 0.65, 5: 1.0, 10: 1.0}


def bar(done, total, width=30):
    filled = round(width * done / total) if total else width
    return f"{'█' * filled}{'░' * (width - filled)} {done:3d}/{total} ({100 * done / total:3.0f}%)"


def fmt_hours(seconds):
    h, m = divmod(round(seconds / 60), 60)
    return f"{h}h{m:02d}"


def status():
    """Rodando, em pausa (fora da janela) ou parado, pelo processo do agendamento."""
    def running(pattern):
        return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0
    if running("src/gradcam.py"):
        return "rodando: Grad-CAM"
    if running("src/gatinhas_k.py"):
        return "rodando: curva de escassez"
    if running("noturno.sh") or running("final.sh"):
        return "aguardando as 22h"
    return "parado (agendamento não está ativo)"


def show():
    # Tempo de referência de cada configuração: média da etapa 3, com todas as fotos.
    ref = pd.read_csv(RESULTS / "gatinhas" / "summary.csv").groupby(["backbone", "regime"])["train_time_s"].mean()

    # Grad-CAM: um modelo salvo por configuração e sessão.
    gc_done = len(list(CHECKPOINTS.glob("gatinhas_*.pt")))
    gc_total = len(CONFIGS) * N_SESSIONS
    gc_left = sum(ref[c] for c in CONFIGS) * N_SESSIONS * (1 - gc_done / gc_total)

    # Curva de escassez: uma linha do summary.csv por treino.
    path = RESULTS / "gatinhas_k" / "summary.csv"
    runs = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["backbone", "regime", "k", "seed"])
    per_k = N_SESSIONS * len(BACKBONES) * len(REGIMES) * len(SEEDS)
    k_lines, k_left = [], 0.0
    for k in KS:
        done_k = runs[runs["k"] == k]
        k_lines.append(f"  k={k:<3d}{bar(len(done_k), per_k)}")
        for b in BACKBONES:
            for r in REGIMES:
                missing = N_SESSIONS * len(SEEDS) - len(done_k.query("backbone == @b and regime == @r"))
                k_left += missing * ref[(b, r)] * K_FACTOR[k]

    left = gc_left + k_left
    last = [l for l in LOG.read_text().splitlines() if l.startswith("[")][-1] if LOG.exists() else "-"

    print(f"Progresso dos treinos — {datetime.now():%d/%m %H:%M} — {status()}\n")
    print(f"Grad-CAM {bar(gc_done, gc_total)}")
    print(f"Curva    {bar(len(runs), per_k * len(KS))}")
    print("\n".join(k_lines))
    print(f"\nfalta ~{fmt_hours(left)} de treino")
    print(f"último registro: {last}")


if __name__ == "__main__":
    if "--watch" in sys.argv:
        try:
            while True:
                print("\033[2J\033[H", end="")  # limpa a tela
                show()
                time.sleep(60)
        except KeyboardInterrupt:
            pass
    else:
        show()
