"""
Etapa 3c: Grad-CAM, para ver para onde cada modelo olha ao decidir.

Com a câmera fixa, um risco é o modelo acertar por um atalho (iluminação, um objeto do fundo)
em vez de olhar para a gata. O Grad-CAM mostra quais regiões da imagem mais pesaram na decisão.

Os mapas precisam vir de um modelo que não viu a foto no treino. Por isso o treino repete o
leave-one-session-out de gatinhas.py e salva o modelo de cada sessão; cada foto é explicada
pelo modelo em que ela estava no teste. Só 3 configurações, cada uma por um motivo:
ResNet18 linear (a que mais errou), MobileNetV2 parcial (a recomendada pelo custo) e
DINOv2 completo (o erro com os chinelos).

Uso (da raiz do projeto, com os outros apps fechados):
    env HF_HUB_OFFLINE=1 caffeinate -i venv/bin/python src/gradcam.py

Se for interrompido, basta rodar de novo: os modelos já salvos são pulados.
Os mapas são gerados no notebook 03, com a função gradcam abaixo.
"""
import pandas as pd
import torch
import torch.nn.functional as F

from data import GATINHAS_CLASSES, load_gatinhas
from gatinhas import SEED, read_csv, run_fold
from models import build_model
from train import CHECKPOINTS, RESULTS, ROOT, get_device

CONFIGS = (("resnet18", "linear"), ("mobilenet_v2", "partial"), ("dinov2_vits14", "full"))
OUT = RESULTS / "gradcam"

# Camada onde o mapa é calculado: a última que ainda guarda a posição de cada região da imagem.
# Nas CNNs, a saída do último estágio convolucional (7x7). No ViT, a entrada da atenção do
# último bloco (16x16 patches): na saída do bloco, os patches já não influenciam a decisão,
# porque a cabeça só lê o token [CLS], então o gradiente neles seria zero.
TARGET_LAYERS = {
    "resnet18": lambda m: m.layer4,
    "mobilenet_v2": lambda m: m.features[18],
    "dinov2_vits14": lambda m: m.blocks[-1].norm1,
}


def checkpoint_path(backbone, regime, session):
    return CHECKPOINTS / f"gatinhas_{backbone}_{regime}_{session}.pt"


def load_fold_model(backbone, regime, session, device="cpu"):
    """Modelo treinado sem a sessão `session` (para explicar as fotos dela)."""
    model = build_model(backbone, len(GATINHAS_CLASSES), regime)
    model.load_state_dict(torch.load(checkpoint_path(backbone, regime, session), map_location=device))
    return model.to(device).eval()


def gradcam(model, backbone, x, target=None):
    """
    Mapa Grad-CAM (224x224, entre 0 e 1) de uma imagem x (1x3x224x224) para a classe `target`
    (por padrão, a classe prevista). Devolve também a classe prevista.

    Ideia: cada canal da camada escolhida detecta algum padrão, em cada posição. O gradiente
    da pontuação da classe em relação a esse canal diz o quanto ele ajuda a decisão. O mapa é
    a soma dos canais pesada por essa importância, e só a parte positiva (o que puxa a favor).
    """
    store = {}

    def hook(module, inputs, output):
        store["act"] = output
        output.register_hook(lambda g: store.__setitem__("grad", g))

    handle = TARGET_LAYERS[backbone](model).register_forward_hook(hook)
    try:
        model.eval()
        # Com o backbone congelado (linear), nada na rede pede gradiente. Pedir gradiente da
        # entrada força o PyTorch a montar o grafo, e assim a camada do meio recebe o seu.
        x = x.clone().requires_grad_(True)
        logits = model(x)
        pred = logits.argmax(1).item()
        model.zero_grad()
        logits[0, pred if target is None else target].backward()
    finally:
        handle.remove()

    act, grad = store["act"].detach(), store["grad"].detach()
    if act.dim() == 3:  # ViT: (1, tokens, canais) -> tira o [CLS] e volta para a grade 16x16
        n = model.num_prefix_tokens
        side = int((act.shape[1] - n) ** 0.5)
        act, grad = (t[:, n:].reshape(1, side, side, -1).permute(0, 3, 1, 2) for t in (act, grad))
    weights = grad.mean(dim=(2, 3), keepdim=True)  # importância de cada canal
    cam = F.relu((weights * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam.cpu().numpy(), pred


def main():
    device = get_device()
    table = load_gatinhas(ROOT / "data")
    CHECKPOINTS.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    preds_path = OUT / "preds.csv"
    preds = read_csv(preds_path)

    for session in table["sessao"].unique():
        train_t = table[table["sessao"] != session]
        test_t = table[table["sessao"] == session]
        for b, r in CONFIGS:
            path = checkpoint_path(b, r, session)
            if path.exists():
                continue
            _, row, fold_preds, model = run_fold(b, r, train_t, test_t, SEED, device)
            torch.save(model.state_dict(), path)
            # As previsões são guardadas para conferir se o retreino repete as do gatinhas.py
            # (no MPS o treino não é 100% determinístico, então pode mudar uma foto ou outra).
            preds += fold_preds
            pd.DataFrame(preds).to_csv(preds_path, index=False)
            print(f"[{b} {r} teste={session}] acc {row['test_acc']:.3f} -> {path.name}", flush=True)


# Obrigatório no macOS: os processos que carregam imagens reimportam este arquivo.
if __name__ == "__main__":
    main()
