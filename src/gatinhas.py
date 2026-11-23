"""
Etapa 3: dataset das gatas, avaliado por leave-one-session-out.

Cada sessão (um dia de coleta) fica de fora uma vez: o modelo treina com as outras sessões
e é testado na que ficou de fora. Assim, o teste é sempre um dia que o modelo nunca viu,
como aconteceria com a câmera em uso. Para cada sessão, treina os 3 modelos x 3 regimes
com a mesma receita da etapa 2 (passos fixos, sem validação, modelo final avaliado).

Uso (da raiz do projeto, com os outros apps fechados):
    env HF_HUB_OFFLINE=1 caffeinate -i venv/bin/python src/gatinhas.py

Se for interrompido, basta rodar de novo: o que já está em results/gatinhas/summary.csv é pulado.
"""
import pandas as pd
from torch.utils.data import DataLoader

from data import GATINHAS_CLASSES, GATINHAS_EVAL_TF, GATINHAS_TRAIN_TF, GatinhasDataset, load_gatinhas
from fewshot import train_fewshot
from models import BACKBONES, REGIMES
from train import RESULTS, ROOT, get_device

# Uma seed só: a variação entre as 6 sessões já mostra o quanto o resultado oscila,
# e 3 seeds triplicariam o tempo (~6 h com uma).
SEED = 0
OUT = RESULTS / "gatinhas"


def read_csv(path):
    return pd.read_csv(path).to_dict("records") if path.exists() else []


def run_fold(backbone, regime, train_t, test_t, seed, device):
    """
    Treina um modelo com as fotos de train_t e testa nas de test_t.

    Devolve o histórico de treino, a linha do resumo, as previsões de cada foto de teste
    e o modelo treinado. Usada também pela curva de escassez (gatinhas_k.py) e pelo Grad-CAM.
    """
    train_set = GatinhasDataset(train_t, GATINHAS_TRAIN_TF)
    test_loader = DataLoader(GatinhasDataset(test_t, GATINHAS_EVAL_TF), batch_size=64)
    hist, test_m, steps, t, model = train_fewshot(backbone, regime, train_set, test_loader,
                                                  len(GATINHAS_CLASSES), seed, device)
    row = {"backbone": backbone, "regime": regime, "sessao_teste": test_t["sessao"].iloc[0],
           "n_treino": len(train_t), "n_teste": len(test_t),
           "test_acc": test_m["acc"], "test_f1": test_m["f1"], "steps": steps, "train_time_s": t}
    # Previsão de cada foto de teste, para analisar erros por classe e por condição.
    preds = (test_t[["sessao", "classe", "arquivo", "condicao"]]
             .assign(backbone=backbone, regime=regime,
                     pred=[GATINHAS_CLASSES[p] for p in test_m["preds"]])
             .to_dict("records"))
    return hist, row, preds, model


def main():
    device = get_device()
    table = load_gatinhas(ROOT / "data")

    (OUT / "csv").mkdir(parents=True, exist_ok=True)
    summary_path, preds_path = OUT / "summary.csv", OUT / "preds.csv"
    rows, preds = read_csv(summary_path), read_csv(preds_path)
    done = {(r["backbone"], r["regime"], r["sessao_teste"]) for r in rows}

    # A sessão fica no laço de fora: se interromper, as sessões completas já servem para análise.
    for session in table["sessao"].unique():
        train_t = table[table["sessao"] != session]
        test_t = table[table["sessao"] == session]
        for b in BACKBONES:
            for r in REGIMES:
                if (b, r, session) in done:
                    continue
                hist, row, fold_preds, _ = run_fold(b, r, train_t, test_t, SEED, device)
                hist.to_csv(OUT / "csv" / f"{b}_{r}_{session}.csv", index=False)
                rows.append(row)
                preds += fold_preds
                # Os dois arquivos são salvos juntos, para nunca ficarem dessincronizados.
                pd.DataFrame(rows).to_csv(summary_path, index=False)
                pd.DataFrame(preds).to_csv(preds_path, index=False)
                print(f"[{b} {r} teste={session}] acc {row['test_acc']:.3f} | f1 {row['test_f1']:.3f}",
                      flush=True)


# Obrigatório no macOS: os processos que carregam imagens reimportam este arquivo.
if __name__ == "__main__":
    main()
