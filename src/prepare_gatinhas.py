"""
Prepara uma sessão (um dia) do dataset das gatas: recorta a região do comedouro
das fotos selecionadas e salva em data/gatinhas/<dia>/<classe>/.

Entrada: data/gatinhas_raw/<dia>/<classe>/*.png (todas as fotos salvas do Frigate)
         data/gatinhas_raw/<dia>/selecao.csv   (colunas: classe, arquivo, hora)

Uso (da raiz do projeto):
    venv/bin/python src/prepare_gatinhas.py 15-10-2026
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "gatinhas_raw"
OUT = ROOT / "data" / "gatinhas"

# Região do comedouro nas imagens 1280x720 da câmera: (x0, y0, x1, y1).
# Quadrado de 520x520 px que contém a gata em todas as visitas, mesmo com o pote mudando
# de lugar, e deixa de fora a data/hora e o logo gravados pela Intelbras.
# É fixo para todas as sessões: assim o modelo vê sempre a mesma parte da cena.
CROP = (380, 200, 900, 720)
EXPECTED_SIZE = (1280, 720)


def prepare_day(day):
    selection = pd.read_csv(RAW / day / "selecao.csv")
    for _, row in selection.iterrows():
        src = RAW / day / row["classe"] / row["arquivo"]
        img = Image.open(src).convert("RGB")
        # Se a câmera mudar de resolução, o recorte deixaria de cair no comedouro.
        if img.size != EXPECTED_SIZE:
            raise ValueError(f"{src.name}: tamanho {img.size}, esperado {EXPECTED_SIZE}")

        dst = OUT / day / row["classe"] / row["arquivo"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Só recorta; o redimensionamento para 224x224 fica com as transforms do data.py.
        img.crop(CROP).save(dst)

    print(f"{day}: {len(selection)} fotos recortadas em {OUT / day}")
    print(selection["classe"].value_counts().to_string())


if __name__ == "__main__":
    prepare_day(sys.argv[1])
