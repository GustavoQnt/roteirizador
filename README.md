# 🚛 Roteirizador — VRPTW Solver Framework

> **Projeto acadêmico** de estudo e experimentação em otimização combinatória aplicada ao Problema de Roteamento de Veículos com Janelas de Tempo (VRPTW — *Vehicle Routing Problem with Time Windows*), um problema NP-Hard clássico da pesquisa operacional.

---

## O Problema

O VRPTW é uma extensão do famoso *Travelling Salesman Problem* (TSP) onde uma frota de veículos heterogênea deve atender um conjunto de clientes dentro de janelas de tempo específicas, respeitando capacidade de carga, distância máxima percorrida e condições de acesso às estradas — tudo isso minimizando o custo total de operação.

No contexto deste projeto, o cenário é inspirado na coleta de grãos em fazendas do agronegócio brasileiro: fazendas no Mato Grosso, Paraná, Goiás e outras regiões agrícolas precisam ser visitadas por uma frota de caminhões (Toco, Truck, Bitrem) com restrições reais como estradas de terra intrafegáveis na época da chuva.

---

## Arquitetura

O projeto é estruturado como um pacote Python modular e bem separado por responsabilidades:

```
roteirizador/
├── models/          # Entidades do domínio: Farm, Depot, Vehicle, Instance, Solution, Route
├── distances/       # Matrizes de distância — Haversine (geográfico) e Euclidiana (Solomon)
├── instances/       # Gerador sintético de instâncias + parser do formato Solomon (.txt)
├── constraints/     # Avaliação de violações: Capacidade, Janela de Tempo, Acesso a Estradas
├── solvers/         # Algoritmos de otimização (SA, GA, ALNS) + construção inicial gulosa
├── benchmark/       # Runner de experimentos com múltiplos solvers, instâncias e seeds
└── visualization/   # Mapa interativo Folium (geo) e plots matplotlib (Solomon)
```

---

## Algoritmos Implementados

| Solver | Sigla | Descrição |
|--------|-------|-----------|
| Simulated Annealing | **SA** | Metaheurística clássica baseada em resfriamento simulado |
| Genetic Algorithm | **GA** | Algoritmo evolutivo com crossover e mutação sobre permutações |
| Adaptive Large Neighborhood Search | **ALNS** | Destruição e reparo adaptativo com seleção de operadores por bandit |

Todos os solvers partem de uma **solução inicial construtiva gulosa** e compartilham a mesma interface `Solver`, tornando fácil adicionar novos algoritmos.

---

## Instâncias

### Sintéticas (geradas)
Instâncias realistas do agronegócio brasileiro: fazendas distribuídas em clusters gaussianos dentro de regiões reais (bounding boxes lat/lon), frota heterogênea, sazonalidade de estradas e janelas de tempo distribuídas ao longo de um horizonte de planejamento de 30 dias.

### Solomon Benchmark
Suporte ao formato padronizado de benchmarks [Solomon (1987)](http://web.cba.neu.edu/~msolomon/problems.htm) — amplamente utilizado na literatura de VRPTW para comparação de resultados.

---

## Dependências

```
Python >= 3.11
numpy >= 1.24
scipy >= 1.10
matplotlib >= 3.7
folium >= 0.14
plotly >= 5.15
```

Instale tudo com:

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # Linux/macOS

pip install -e .
```

---

## Como usar

### Gerar instâncias sintéticas

```bash
python scripts/generate_instances.py --sizes 25 50 100 --region parana --season rainy
```

### Rodar um solver

```bash
# Instância gerada
python scripts/run_solver.py --solver SA --instance generated --num-farms 50 --time 60

# Instância Solomon
python scripts/run_solver.py --solver ALNS --instance solomon --solomon-file data/solomon/C101.txt --time 60

# Com visualização (abre mapa no browser)
python scripts/run_solver.py --solver GA --instance generated --num-farms 25 --time 30 --visualize
```

### Benchmark comparativo

```bash
python scripts/run_benchmark.py --farm-sizes 25 50 --time 30 --iterations 5000 --seeds 1 2 3
```

Os resultados são salvos em `output/results/benchmark.json`.

---

## Visualização

Para instâncias geradas (geo), o mapa interativo usa **Folium** com camadas por rota, popups de chegada/saída e marcadores por prioridade. Para instâncias Solomon (euclidiano), é gerado um plot **matplotlib**.

```bash
python scripts/run_solver.py --solver SA --instance generated --num-farms 50 --time 60 --visualize
# → output/maps/generated_50_mato_grosso_SA.html
```

---

## Testes

```bash
pytest tests/ -v
```

Cobertura: modelos, distâncias, parser Solomon, construção inicial, solvers e constraints.

---

## Contexto Acadêmico

Este projeto é um **trabalho de estudo** sobre otimização combinatória e metaheurísticas aplicadas a problemas reais de logística. O VRPTW é NP-Hard — não existe algoritmo polinomial conhecido capaz de resolvê-lo otimamente para instâncias grandes — o que motiva o uso de heurísticas e metaheurísticas que buscam soluções de boa qualidade em tempo prático.

As instâncias geradas e os algoritmos implementados foram projetados para reproduzir desafios reais do agronegócio brasileiro: sazonalidade climática, heterogeneidade da frota, restrições de acesso e priorizações críticas de colheita.

---

## Regiões disponíveis

| Região | Bounding Box |
|--------|-------------|
| `mato_grosso` | -15° a -9.5°S, -59° a -51°W |
| `parana` | -26.5° a -22.5°S, -54.5° a -49°W |
| `goias` | -19.5° a -13°S, -51.5° a -46°W |
| `mato_grosso_do_sul` | -24.5° a -18°S, -58° a -53°W |
| `bahia_oeste` | -15° a -10.5°S, -46.5° a -42.5°W |
