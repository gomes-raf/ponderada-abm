# Ponderada: um Transformer para o abM

**Nome:** Rafael Gomes Ferreira
**Matrícula:** A2025.1A.0190

## Como rodar os testes

```sh
python -m pip install -r requirements.txt
python -m pytest testes -q
```

## Um Transformer resolve o abM melhor que uma RNN?

**Sustentam:** com 40 símbolos, o Transformer mantém 100% nas 3 seeds e a RNN simples cai para 32% a 64%,
chutando perto do acaso, então nessa configuração o Transformer supera a RNN simples.

**Não sustentam** que o Transformer seja melhor em geral: no teste sem repetição os dois empatam em 100%, a LSTM
também acerta 100% com 40 símbolos, são só 3 seeds com uma única configuração de hiperparâmetros, e os parâmetros
são parecidos mas não iguais (12.899 contra 17.379).

## Seeds extras (números do caderno)

O `ponderada.ipynb` roda cada experimento com uma seed, e os números dele estão no `resultados.json`.
Alguns quadros do caderno pedem 3 seeds, e outros pedem medidas que o notebook não calcula. Esses números vêm do
`seeds_extras.py`, que usa os mesmos dados, modelos e hiperparâmetros do notebook e não altera nenhum dos dois:

```sh
python seeds_extras.py   # grava seeds_extras.json
```

- **Seeds:** a seed 0 usa o mesmo offset do notebook e reproduz os números dele; as seeds 1 e 2 somam 100 e 200 ao offset.
- **Experimentos:** sem posição e escala 0,1; RNN simples e Transformer com 16 e 40 símbolos; a RNN com 40 símbolos
  dividida em duas metades pela distância da letra pedida ao fim; e a entrada como número (`x * w + c`, com a = 1,
  b = 2, c = 3 e M = 4), que é a extensão do caderno.
- **Diferenças de nomenclatura:** neste notebook a resposta é lida na posição do M, não num token de leitura.
  O caderno conta camadas e cabeças a partir de 1, e o notebook a partir de 0, então a "camada 2, cabeça 1" do caderno
  é a `camada1_cabeca0` do `resultados.json`.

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
