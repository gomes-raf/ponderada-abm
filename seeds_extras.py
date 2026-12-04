"""Seeds extras para o caderno: sem posição e escala 0,1.

Usa os mesmos dados, modelo e hiperparâmetros do ponderada.ipynb. Só muda a
semente de inicialização e de treino. A seed 0 reproduz o offset usado no
notebook; as seeds 1 e 2 somam 100 e 200 a esse offset.

Não altera o notebook nem o resultados.json. Grava seeds_extras.json.

    python seeds_extras.py
"""
import json

import numpy as np
import torch

import abm
from abm import acuracia, prever, treinar
from modelo import TransformerAbM

MATRICULA = "A2025.1A.0190"
HP = {"d_modelo": 32, "n_cabecas": 2, "n_camadas": 2, "d_ff": 64,
      "epocas": 30, "lr": 3e-3, "tamanho_lote": 128}

D = abm.conjuntos(MATRICULA)
V = D["variante"]
K = V["k"]
X, y, _ = D["treino"]
Xt, yt, _ = D["teste"]


def roda(escala, offset):
    torch.manual_seed(V["semente"] + offset)
    m = TransformerAbM(K + 1, K, abm.id_m(K), d_modelo=HP["d_modelo"], n_cabecas=HP["n_cabecas"],
                       n_camadas=HP["n_camadas"], d_ff=HP["d_ff"], escala_posicao=escala)
    treinar(m, X, y, epocas=HP["epocas"], lr=HP["lr"], tamanho_lote=HP["tamanho_lote"],
            semente=V["semente"] + offset)
    return round(acuracia(prever(m, Xt), yt), 4)


# offsets do notebook: sem posição = 2, escala 0,1 = 10
EXPERIMENTOS = {"sem_posicao": (0.0, 2), "escala_0.1": (0.1, 10)}
EXTRAS = [0, 100, 200]
R = {"matricula": V["matricula"], "offsets_extras": EXTRAS}
for nome, (escala, base) in EXPERIMENTOS.items():
    accs = [roda(escala, base + extra) for extra in EXTRAS]
    R[nome] = {"seeds": accs, "media": round(sum(accs) / len(accs), 4)}
    print(nome, R[nome])


# ----------------------------------------------------------------------------
# RNN simples vs. Transformer, 16 e 40 símbolos (mesmos offsets do notebook)
# ----------------------------------------------------------------------------
def modelo_novo(nome, offset):
    torch.manual_seed(V["semente"] + offset)
    if nome == "transformer":
        return TransformerAbM(K + 1, K, abm.id_m(K), d_modelo=HP["d_modelo"],
                              n_cabecas=HP["n_cabecas"], n_camadas=HP["n_camadas"],
                              d_ff=HP["d_ff"], escala_posicao=1.0)
    return abm.RNNAbM(K + 1, K, d_embedding=HP["d_modelo"], d_oculto=96, tipo="rnn")


def treina_e_preve(nome, offset, Xtr, ytr, Xte):
    m = modelo_novo(nome, offset)
    treinar(m, Xtr, ytr, epocas=HP["epocas"], lr=HP["lr"], tamanho_lote=HP["tamanho_lote"],
            semente=V["semente"] + offset)
    return m, prever(m, Xte)


Xl, yl, _ = D["treino_longo"]
Xlt, ylt, plt_ = D["teste_longo"]
# offsets do notebook: 16 símbolos -> transformer 1, rnn 30; 40 símbolos -> transformer 40, rnn 41
BASES = {"16": {"transformer": 1, "rnn": 30}, "40": {"transformer": 40, "rnn": 41}}
DADOS = {"16": (X, y, Xt, yt), "40": (Xl, yl, Xlt, ylt)}
for comp, bases in BASES.items():
    Xtr, ytr, Xte, yte = DADOS[comp]
    R["comp_" + comp] = {}
    for nome, base in bases.items():
        accs, pred0 = [], None
        for extra in EXTRAS:
            m, pr = treina_e_preve(nome, base + extra, Xtr, ytr, Xte)
            accs.append(round(acuracia(pr, yte), 4))
            if extra == 0:
                pred0 = pr
        R["comp_" + comp][nome] = {"seeds": accs, "params": abm.contar_parametros(m)}
        print(comp, nome, R["comp_" + comp][nome])
        if comp == "40" and nome == "rnn":
            # seed 0: divide o teste em duas metades pela distância do alvo ao fim
            dist = abm.distancia_ao_fim(plt_, V["gap"], abm.COMPRIMENTO_LONGO)
            ordem = np.argsort(dist, kind="stable")
            perto, longe = ordem[: len(ordem) // 2], ordem[len(ordem) // 2:]
            R["rnn_40_seed0_metades"] = {
                "perto_do_fim": round(acuracia(pred0[perto], yte[perto]), 4),
                "longe_do_fim": round(acuracia(pred0[longe], yte[longe]), 4),
                "distancias_perto": [int(dist[perto].min()), int(dist[perto].max())],
                "distancias_longe": [int(dist[longe].min()), int(dist[longe].max())],
            }
            print(R["rnn_40_seed0_metades"])


# ----------------------------------------------------------------------------
# Extensão do caderno: entrada como número (x * w + c em vez de um vetor por símbolo)
# a = 1, b = 2, c = 3, ..., M = k + 1. Mesmos offsets do Transformer completo.
# ----------------------------------------------------------------------------
class EntradaEscalar(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(1, d)

    def forward(self, ids):
        return self.lin((ids + 1).float().unsqueeze(-1))


accs = []
for extra in EXTRAS:
    off = 1 + extra
    torch.manual_seed(V["semente"] + off)
    m = TransformerAbM(K + 1, K, abm.id_m(K), d_modelo=HP["d_modelo"], n_cabecas=HP["n_cabecas"],
                       n_camadas=HP["n_camadas"], d_ff=HP["d_ff"])
    m.embedding = EntradaEscalar(HP["d_modelo"])
    treinar(m, X, y, epocas=HP["epocas"], lr=HP["lr"], tamanho_lote=HP["tamanho_lote"],
            semente=V["semente"] + off)
    accs.append(round(acuracia(prever(m, Xt), yt), 4))
R["entrada_escalar"] = {"seeds": accs}
print("entrada_escalar", R["entrada_escalar"])

with open("seeds_extras.json", "w", encoding="utf-8") as f:
    json.dump(R, f, indent=2, ensure_ascii=False)
