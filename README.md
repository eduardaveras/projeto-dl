# gatinhas-dl

**Reconhecimento de indivíduos (gatas) com poucos dados: CNNs vs. ViT em diferentes regimes de especialização**

Projeto da disciplina de Deep Learning 
---

## 1. Ideia geral

Identificar qual das minhas gatas aparece numa câmera fixa ("Gata Branca", "Gata com Bolinhas Pretas" ou "Vazio") usando apenas **23 imagens por classe**.

O problema é de **reconhecimento de indivíduos** (distinguir dois animais da mesma espécie), não de classificação genérica. Por isso, o projeto compara como diferentes backbones pré-treinados e diferentes níveis de especialização se comportam quando os dados são escassos.

### Pergunta de pesquisa

> A melhor forma de especializar uma rede pré-treinada muda quando os dados ficam escassos? E isso depende do backbone (CNN supervisionada vs. ViT auto-supervisionado)?

### Hipóteses

- **H1:** Com muitos dados (Pets completo), o full fine-tuning é o melhor regime. Com poucos dados (Pets few-shot e gatas), o linear probing passa a ganhar.
- **H2:** No full fine-tuning com k muito pequeno, as CNNs (ResNet18, MobileNetV2) sofrem menos overfitting que o ViT, por causa do viés indutivo convolucional.
- **H3:** No linear probing, o ViT-S/DINOv2 supera as CNNs, porque suas features congeladas já separam bem instâncias parecidas.
- **H4 (qualitativa):** Com câmera fixa, parte dos acertos pode vir de atalhos (fundo, posição, iluminação). O Grad-CAM deve revelar isso.

---

## 2. Etapas

```
Pets completo (~3.7k)  →  Pets com k imagens/classe  →  Gatinhas (~20–30/classe)
 [BASELINE, 20/10]          [INOVAÇÃO: escassez         [INOVAÇÃO: problema real]
                             controlada]
 mesmos 3 regimes ──────────── mesmos 3 regimes ────────── mesmos 3 regimes
```

### Etapa 1: Baseline

Não há um artigo base com resultados no Oxford Pets para as CNNs (os artigos da ResNet e da MobileNetV2 reportam ImageNet). Por isso, a etapa de "implementar sem modificações" é feita assim:

1. **Reprodução:** cada modelo é treinado no Pets completo com a **receita padrão** dele, fixada antes de rodar e igual para todos:
   - CNNs: full fine-tuning.
   - DINOv2: linear probing, como no artigo original, que reporta resultado no Pets *(número a confirmar)*.
2. **Extra:** a tabela completa de 3 modelos × 3 regimes no Pets completo. Ela serve de **referência com bastante dado** para comparar com as etapas de escassez.

Sem busca extensa de hiperparâmetros: no máximo uma varredura pequena e igual para todos (ex.: 3 valores de LR), escolhida pela **validação**, nunca pelo test.

### Etapa 2: Inovação, escassez controlada (Pets few-shot)

Os mesmos 3 modelos × 3 regimes, com k ∈ {5, 10, 20, 30} imagens por classe sorteadas do treino do baseline (sorteio aninhado: as imagens de k=5 estão dentro das de k=10, e assim por diante) e 3 seeds. Sem validação, porque com 5 imagens por classe não sobra nada para ela: todo treino tem ~1000 passos (k=30 → 15 épocas, como no baseline; k=5 → 84 épocas) e o modelo final é avaliado uma vez no teste completo. Isso mostra como cada regime se comporta à medida que os dados diminuem.

### Etapa 3: Inovação, as gatas

1. **Coleta:** 6 sessões (dias 15 a 20/10) de uma câmera fixa, de dia, de noite (lâmpada) e no infravermelho. Uma foto por visita da gata, com pelo menos ~40 min entre fotos da mesma classe no mesmo dia. 23 fotos por classe, 69 no total. O `prepare_gatinhas.py` recorta a região da tigela (520×520) a partir dos frames escolhidos em `data/gatinhas_raw/<sessao>/selecao.csv` e salva em `data/gatinhas/<sessao>/<classe>/`.
2. **Divisão: leave-one-session-out.** Cada sessão vira teste uma vez, e o modelo treina nas outras 5. A pergunta respondida é: *o modelo reconhece a gata num dia novo?* (com a luz de fora, a manta do sofá e os objetos do chão diferentes). A medida principal junta as 69 previsões, cada foto prevista uma vez por um modelo que não a viu, com intervalo de Wilson (95%).
3. **Treino:** a mesma receita da etapa 2 (1000 passos, sem validação), cabeça com 3 saídas, 1 seed. Aumento de dados com recorte de pelo menos 50% da área (a gata é pequena e às vezes fica na borda) e avaliação só redimensionando, sem recorte central.
4. **Curva de escassez:** o mesmo protocolo com só k ∈ {1, 2, 3, 5, 10} fotos por classe (sorteio aninhado), para ver com quantas fotos já funciona.
5. **Grad-CAM:** ResNet18 linear, MobileNetV2 parcial e DINOv2 completo retreinados por sessão, salvando os modelos; cada foto é explicada pelo modelo que não a viu.

O modelo das gatas parte direto dos pesos ImageNet/DINOv2, os mesmos de partida do Pets, para que só o dataset mude.

---

## 3. Abordagem

### Modelos (backbones)

| Modelo | Params | Pré-treino | Por quê |
|---|---|---|---|
| ResNet18 | ~11,7M | ImageNet supervisionado | CNN clássica (He et al., 2016) |
| MobileNetV2 | ~3,5M | ImageNet supervisionado | CNN eficiente (Sandler et al., 2018) |
| ViT-S/14 (DINOv2) | ~21M | Auto-supervisionado (LVD-142M) | Sem viés convolucional; features genéricas fortes (Oquab et al., 2023) |

### Regimes de especialização

Em todos os regimes, a última camada é **substituída** por uma nova (37 saídas no Pets, 3 nas gatas), que começa aleatória e sempre é treinada. O que muda é quanto do resto da rede também treina:

| Regime | Camada nova | Resto da rede | Definição por modelo |
|---|---|---|---|
| **Linear probing** | treina | congelado | backbone com `requires_grad = False` |
| **Partial fine-tuning** | treina | último quarto dos blocos | ResNet18: `layer4` (2 de 8 blocos, 75% dos params) · MobileNetV2: `features[14:]` (4 de 17 blocos + conv final, 76%) · ViT: últimos 3 de 12 blocos + norm (25%) |
| **Full fine-tuning** | treina | tudo treina | LR baixa (ou LR discriminativa) para não destruir as features pré-treinadas |

### Receita padrão (igual para todos os modelos e regimes)

- AdamW, weight decay `1e-4`, com duas LRs:
  - cabeça nova: `1e-3` (começa aleatória e precisa aprender do zero)
  - backbone (partes descongeladas): `1e-4` nas CNNs e `1e-5` no ViT. Com `1e-4`, o full fine-tuning do DINOv2 ficou no nível do chute (~3%); com `1e-5`, chegou a 82% de validação em 2 épocas num subconjunto
- Scheduler cosine, 15 épocas, batch 16 (com 32, o ViT em full fine-tuning não cabe nos 8 GB do M1)
- Treino: `RandomResizedCrop(224)` + flip horizontal · Avaliação: `Resize(256)` + `CenterCrop(224)`
- Melhor checkpoint escolhido pela validação; o teste é avaliado uma única vez, com esse checkpoint

**Hardware:** MacBook M1, 8 GB de RAM (MPS). Tempo estimado do baseline completo (9 rodadas + 2 de LR alta): ~4 h. Fechar outros apps durante o treino para evitar swap.

### Protocolo experimental

- **Divisões:** no Pets, o `trainval` é dividido em treino e validação, e o `test` é usado **só** no final. Nas gatas, a divisão é leave-one-session-out.
- **Seeds:** 1 seed no baseline (Pets completo), 3 seeds na escassez controlada (média ± desvio) e 1 seed nas gatas (as 6 sessões já são 6 treinos diferentes; incerteza pelo intervalo de Wilson).
- **Logs:** métricas por época salvas em CSV (`results/csv/`) para análise em Pandas/Seaborn.
- **Estatística:** teste pareado (Wilcoxon ou t pareado) entre configurações.

### Métricas

- Acurácia e **F1 macro**, além das métricas por classe nas gatas (a classe "Vazio" é fácil e infla a média).
- Gap de generalização (acurácia de treino − acurácia de validação) como medida de overfitting.
- Tempo de inferência (batch = 1, com warm-up, `torch.mps.synchronize()`, em MPS e CPU), nº de parâmetros e FLOPs.
- Qualitativo: Grad-CAM (nas CNNs e no ViT).

---

## 4. Resultados esperados

- **Baseline (Pets completo):** CNNs com a receita padrão na faixa de ~90% de acurácia. O DINOv2 em linear probing deve ficar próximo do valor do artigo. Na tabela 3×3, o full fine-tuning deve ser o melhor ou empatar.
- **Pets few-shot:** curvas acurácia × k com um "ponto de cruzamento" entre regimes. O DINOv2 deve dominar com k pequeno em linear probing.
- **Gatinhas:** a ordem dos regimes deve se inverter em relação ao Pets completo, com linear probing competitivo ou melhor. O Grad-CAM deve indicar se o modelo olha para a gata ou para o fundo.
- **Custo-benefício:** a MobileNetV2 deve ter o menor tempo de inferência. O trade-off acurácia × latência será mostrado num gráfico.

### Resultados do baseline (acurácia no teste, %)

| Backbone | Linear | Parcial | Completo |
|---|---|---|---|
| ResNet18 | 89,0 | 89,8 | 89,7 |
| MobileNetV2 | 90,5 | 90,8 | 90,3 |
| ViT-S DINOv2 | 94,7 | 95,2 | 94,5 |

- Com dados abundantes, o regime quase não importa (≤ 0,8 ponto de diferença); o backbone pesa muito mais.
- O DINOv2 linear (94,7%) fica 0,4 ponto abaixo do valor do artigo (95,1%), o que valida a replicação.
- Nas CNNs, o ajuste das camadas ajuda nas raças de gatos (ResNet18: 82,1% → 88,0%) e piora levemente nas de cães.

### Teste da taxa de aprendizado

Uma primeira rodada exploratória (ResNet18 com Adam e `lr=1e-3` na rede inteira, sem validação separada) ficou em ~61% de acurácia, bem abaixo do esperado. A hipótese é que uma LR alta no full fine-tuning destrói as features pré-treinadas. Para testar isso de forma controlada, o `run_baseline.py` repete o full fine-tuning mudando **só** a LR do backbone para 10× a receita padrão:

| Modelo | Receita padrão | LR alta |
|---|---|---|
| ResNet18 | `1e-4` | `1e-3` |
| MobileNetV2 | `1e-4` | `1e-3` |
| ViT-S DINOv2 | `1e-5` | `1e-4` |

Os resultados ficam marcados como `experiment = lr_alta` em `results/summary.csv` e aparecem na seção 3.4 do notebook.

### Resultados da escassez controlada (acurácia no teste, %, média de 3 seeds)

| Backbone | Regime | k=5 | k=10 | k=20 | k=30 | Pets completo |
|---|---|---|---|---|---|---|
| ResNet18 | Linear | 80,4 | 85,5 | 87,6 | 88,7 | 89,0 |
| | Parcial | 68,9 | 79,9 | 84,7 | 87,0 | 89,8 |
| | Completo | 64,1 | 76,1 | 83,0 | 86,0 | 89,7 |
| MobileNetV2 | Linear | 80,4 | 86,2 | 88,6 | 89,4 | 90,5 |
| | Parcial | 73,3 | 82,0 | 86,2 | 88,3 | 90,8 |
| | Completo | 68,6 | 79,6 | 85,3 | 87,6 | 90,3 |
| ViT-S DINOv2 | Linear | 85,6 | 90,5 | 92,8 | 93,5 | 94,7 |
| | Parcial | 83,5 | 90,5 | 92,7 | 93,6 | 95,2 |
| | Completo | 81,0 | 88,8 | 91,6 | 93,0 | 94,5 |

- **H1 confirmada:** com poucos dados, o linear venceu o ajuste completo em todas as 36 comparações (modelo × k × seed). Com k=5, a diferença é de 16 pontos na ResNet18, 12 na MobileNetV2 e 5 no DINOv2.
- **H2 invertida:** o DINOv2 foi o que menos perdeu no ajuste completo, e não as CNNs. Mas ele treina com LR 10× menor, então o resultado não separa o efeito da arquitetura do efeito da LR.
- **H3 confirmada:** no linear, o DINOv2 fica 4 a 5 pontos à frente da melhor CNN em todo k, a mesma distância do Pets completo.
- Com k=5, todos os regimes chegam a ~99% no treino; o que muda é o teste. O maior desvio entre seeds foi de 2,6 pontos.

### Resultados das gatas (acurácia sobre as 69 fotos, %)

| Backbone | Regime | k=1 | k=2 | k=3 | k=5 | k=10 | todas (~19) |
|---|---|---|---|---|---|---|---|
| ResNet18 | Linear | 87,0 | 92,8 | 94,2 | 94,2 | 95,7 | 97,1 |
| | Parcial | 85,5 | 88,4 | 89,9 | 95,7 | 98,6 | 97,1 |
| | Completo | 53,6 | 60,9 | 89,9 | 95,7 | 95,7 | 100,0 |
| MobileNetV2 | Linear | 85,5 | 82,6 | 89,9 | 92,8 | 97,1 | 98,6 |
| | Parcial | 65,2 | 81,2 | 92,8 | 97,1 | 100,0 | 100,0 |
| | Completo | 49,3 | 73,9 | 89,9 | 97,1 | 100,0 | 100,0 |
| ViT-S DINOv2 | Linear | 95,7 | 97,1 | 98,6 | 98,6 | 98,6 | 98,6 |
| | Parcial | 95,7 | 100,0 | 98,6 | 97,1 | 98,6 | 100,0 |
| | Completo | 78,3 | 78,3 | 94,2 | 98,6 | 100,0 | 97,1 |

- **Com todas as fotos, todos ficam no teto** (0 a 2 erros em 69): os intervalos de Wilson se sobrepõem, então não dá para separar modelos nem regimes. A MobileNetV2 é a mais vantajosa por custo (~1,5–2 min por treino no linear/parcial, contra 6–18 min do DINOv2).
- **Com poucas fotos, H1, H2 e H3 se repetem como no Pets:** com k=1, o completo cai para ~50% nas CNNs e ~78% no DINOv2, e o DINOv2 linear acerta 95,7% com uma foto por classe.
- **Overfitting:** todos chegam a ~100% no treino; com k=1–2, o teste fica até ~50 pontos abaixo no completo das CNNs, e com k≥10 a distância cai para 0–4 pontos.
- **Erros e Grad-CAM (H4):** os erros vêm da gata branca contra a parede branca, de gatas pequenas, de costas ou borradas. Os dois erros da ResNet18 linear olham para o sofá, e não para a gata; o erro do DINOv2 completo numa foto vazia (→ Bolas) olha exatamente para uns chinelos pretos no chão.

---

## 5. Estrutura do repositório

O código é construído **do zero e passo a passo**. As funções reutilizáveis ficam em `src/`, e os notebooks só chamam essas funções e mostram o que está acontecendo (imagens, shapes, curvas, tabelas).

```
gatinhas-dl/
├── data/                    # datasets (só data/gatinhas/ vai para o git)
│   ├── oxford-iiit-pet/     # baixado automaticamente pelo código
│   ├── gatinhas_raw/        # frames originais + selecao.csv por sessão (fora do git)
│   └── gatinhas/            # recortes: <sessao>/<classe>/videoframe_*.png (no git)
├── src/
│   ├── check_env.py         # verifica o dispositivo (MPS) e o tamanho do dataset
│   ├── data.py              # transforms, divisão treino/val/teste, DataLoaders
│   ├── models.py            # backbone pré-treinado + cabeça nova + regime (o que congela)
│   ├── train.py             # loop de treino/avaliação, CSV por época, checkpoint, teste
│   ├── run_baseline.py      # roda as 9 combinações no Pets (no terminal)
│   ├── fewshot.py           # etapa 2: Pets com k imagens por classe (no terminal)
│   ├── prepare_gatinhas.py  # etapa 3: recorta as fotos escolhidas das gatas
│   ├── gatinhas.py          # etapa 3: leave-one-session-out com todas as fotos
│   ├── gatinhas_k.py        # etapa 3: curva de escassez (k fotos por classe)
│   ├── gradcam.py           # etapa 3: modelos por sessão + função do Grad-CAM
│   └── progresso.py         # barras de progresso dos treinos da etapa 3
├── notebooks/
│   ├── 01_baseline.ipynb    # dados, modelos e análise dos resultados do baseline
│   ├── 02_fewshot.ipynb     # análise da escassez controlada (curvas acurácia × k)
│   └── 03_gatinhas.ipynb    # gatas: acurácia, erros, curva de escassez, overfitting, Grad-CAM
├── checkpoints/             # modelos salvos (ignorado pelo git)
└── results/                 # summary.csv, csv/, preds/, figures/, fewshot/, gatinhas/, gatinhas_k/, gradcam/
```

### Ambiente

Python 3.12 (Homebrew). O DINOv2 é carregado pela `timm` (`vit_small_patch14_dinov2.lvd142m`), com os mesmos pesos oficiais: ela já cria a cabeça com o número de classes certo e ajusta a resolução de entrada para 224 numa única chamada.

```bash
/opt/homebrew/bin/python3.12 -m venv venv
source venv/bin/activate
pip install torch torchvision timm scikit-learn pandas matplotlib seaborn ipykernel
python src/check_env.py          # confere MPS e dataset
```

Versões usadas: torch 2.14.1, torchvision 0.29.1, timm 1.0.30.

Notebooks: abrir em `notebooks/` no VS Code com o kernel do `venv`.

### Rodar o baseline (~4 h)

No terminal, da raiz do projeto, com os outros apps fechados:

```bash
caffeinate -i venv/bin/python src/run_baseline.py
```

Se for interrompido, é só rodar de novo: os experimentos que já estão em `results/summary.csv` são pulados. Depois, a seção 3 do notebook lê os resultados e gera tabela, curvas e matriz de confusão.

### Rodar a escassez controlada (~13 h)

```bash
env HF_HUB_OFFLINE=1 caffeinate -i venv/bin/python src/fewshot.py
```

`HF_HUB_OFFLINE=1` usa os pesos do DINOv2 já baixados, sem consultar o Hugging Face. Também retoma de onde parou; os resultados vão para `results/fewshot/` e são analisados no notebook 02.

### Rodar a etapa 3 (gatas)

```bash
env HF_HUB_OFFLINE=1 caffeinate -i -s venv/bin/python src/gatinhas.py     # todas as fotos (~5 h)
env HF_HUB_OFFLINE=1 caffeinate -i -s venv/bin/python src/gradcam.py      # modelos do Grad-CAM (~2,5 h)
env HF_HUB_OFFLINE=1 caffeinate -i -s venv/bin/python src/gatinhas_k.py   # curva de escassez (~20 h)
venv/bin/python src/progresso.py --watch                                  # acompanha o progresso
```

Todos retomam de onde pararam. `caffeinate -i -s` mantém o Mac acordado mesmo com a tela apagada (no carregador). Os resultados vão para `results/gatinhas/`, `results/gradcam/` (modelos em `checkpoints/`) e `results/gatinhas_k/`, e são analisados no notebook 03.

---

## Referências

- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L. Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.
- A. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.
- M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024.
- S. Kornblith, J. Shlens, Q. V. Le. *Do Better ImageNet Models Transfer Better?* CVPR 2019.
- O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar. *Cats and Dogs.* CVPR 2012 (Oxford-IIIT Pet).
- R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
- D. R. Roberts et al. *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.* Ecography 2017.
- S. Beery, G. Van Horn, P. Perona. *Recognition in Terra Incognita.* ECCV 2018.
