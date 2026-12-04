# Ponderada: um Transformer para o abM

**Nome:** Rafael Gomes Ferreira
**Matrícula:** A2025.1A.0190

## Como rodar os testes

```sh
python -m pip install -r requirements.txt
python -m pytest testes -q
```

## Um Transformer resolve o abM melhor que uma RNN?

**Sustentam:** com 40 símbolos, o Transformer acerta 100% e a RNN simples cai para 35,65%, abaixo até da
regra da maioria (41,7%) e sem depender da distância (28% a 42%), então nessa configuração o Transformer
supera a RNN simples.

**Não sustentam** que o Transformer seja melhor em geral: com 16 símbolos os três modelos empatam em 100%,
a LSTM também acerta 100% com 40 símbolos, os resultados vêm de uma só seed e uma única configuração de
hiperparâmetros, e os parâmetros são parecidos, mas não iguais (12.899 na RNN, 16.019 na LSTM e 17.379 no
Transformer).

---

## O que fazer 

1. **Implemente os TODO**, sem mudar nada fora deles:
   - `modelo.py`: `codificacao_posicional`, `AtencaoMultiCabeca.forward` e `BlocoEncoder.forward`;
   - `analise.py`: `regra_da_maioria` e `teste_de_troca`.

   Não use `nn.MultiheadAttention`, `nn.TransformerEncoder` nem `F.scaled_dot_product_attention`.
   O `abm.py` vem pronto e não deve ser alterado.
2. **Rode os testes** até todos passarem: `python -m pytest testes -q`.
3. **Rode o notebook** `ponderada.ipynb` com a sua matrícula, do início ao fim (*Run All*), sem mudar os
   hiperparâmetros. Ele leva alguns minutos em CPU e grava `resultados.json`.
4. **Preencha o caderno** (`caderno.html`, no drive da turma). **Baixe o arquivo** e abra no navegador (Chrome,
   Edge ou Firefox): a pré-visualização do Drive mostra só o código. Use sempre o mesmo computador e o mesmo
   navegador, porque o que você escreve fica guardado nele. No fim, clique em *Baixar PDF* e salve como
   `caderno.pdf` na raiz do repositório.

## Entrega

O link deste repositório no GitHub, com:

- `modelo.py` e `analise.py` implementados;
- `ponderada.ipynb` executado, com as saídas;
- `resultados.json`;
- `caderno.pdf`;
- este README com nome, matrícula e o comando dos testes.
