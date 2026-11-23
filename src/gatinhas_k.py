"""
Etapa 3b: curva de escassez nas gatas.

Com todas as fotos de treino (~18-20 por classe), todos os modelos ficam perto de 100%
(gatinhas.py). Aqui o leave-one-session-out se repete, mas em cada sessão o treino usa só
k fotos por classe, sorteadas das outras sessões, para ver a partir de quantas fotos o
reconhecimento começa a falhar e se os regimes voltam a se separar.

Uso (da raiz do projeto, com os outros apps fechados):
    env HF_HUB_OFFLINE=1 caffeinate -i venv/bin/python src/gatinhas_k.py

Se for interrompido, basta rodar de novo: o que já está em results/gatinhas_k/summary.csv é pulado.
"""
import pandas as pd

from data import load_gatinhas
from gatinhas import read_csv, run_fold
from models import BACKBONES, REGIMES
from train import RESULTS, ROOT, get_device

KS = (1, 2, 3, 5, 10)
# Uma seed para começar. Com k pequeno, o sorteio pesa muito, mas as 6 sessões já são 6
# sorteios diferentes (cada uma sorteia do seu próprio treino). Se sobrar tempo, basta
# acrescentar seeds aqui e rodar de novo: o que já existe é pulado.
SEEDS = (0,)
OUT = RESULTS / "gatinhas_k"


def sample_k(train_t, k, seed):
    """
    k fotos por classe. Embaralha cada classe uma vez (com a seed) e pega as k primeiras, então
    os sorteios são aninhados: as fotos de k=1 estão dentro das de k=2, que estão dentro das de
    k=3, e assim por diante. Assim, a diferença entre dois pontos da curva vem só das fotos a mais.
    """
    shuffled = train_t.groupby("classe", group_keys=False).sample(frac=1, random_state=seed)
    return shuffled.groupby("classe").head(k)


def main():
    device = get_device()
    table = load_gatinhas(ROOT / "data")

    (OUT / "csv").mkdir(parents=True, exist_ok=True)
    summary_path, preds_path = OUT / "summary.csv", OUT / "preds.csv"
    rows, preds = read_csv(summary_path), read_csv(preds_path)
    done = {(r["backbone"], r["regime"], r["k"], r["seed"], r["sessao_teste"]) for r in rows}

    # k no laço de fora (do menor para o maior): se interromper, os k completos já servem
    # para análise, e os k pequenos, que treinam mais rápido, ficam prontos primeiro.
    for s in SEEDS:
        for k in KS:
            for session in table["sessao"].unique():
                train_t = sample_k(table[table["sessao"] != session], k, s)
                test_t = table[table["sessao"] == session]
                for b in BACKBONES:
                    for r in REGIMES:
                        if (b, r, k, s, session) in done:
                            continue
                        hist, row, fold_preds, _ = run_fold(b, r, train_t, test_t, s, device)
                        hist.to_csv(OUT / "csv" / f"{b}_{r}_k{k}_s{s}_{session}.csv", index=False)
                        rows.append({**row, "k": k, "seed": s})
                        preds += [{**p, "k": k, "seed": s} for p in fold_preds]
                        pd.DataFrame(rows).to_csv(summary_path, index=False)
                        pd.DataFrame(preds).to_csv(preds_path, index=False)
                        print(f"[{b} {r} k={k} seed={s} teste={session}] acc {row['test_acc']:.3f}",
                              flush=True)


# Obrigatório no macOS: os processos que carregam imagens reimportam este arquivo.
if __name__ == "__main__":
    main()
