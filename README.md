# 🚛 Roteirizador — VRPTW Solver Framework

> **Projeto acadêmico** de estudo e experimentação em otimização combinatória aplicada ao Problema de Roteamento de Veículos com Janelas de Tempo (VRPTW — *Vehicle Routing Problem with Time Windows*), um problema NP-Hard clássico da pesquisa operacional.

---

## O Problema

O VRPTW é uma extensão do *Travelling Salesman Problem* (TSP) onde uma frota de veículos heterogênea deve atender clientes dentro de janelas de tempo específicas, respeitando capacidade de carga, distância máxima e condições de acesso às estradas — minimizando o custo total de operação.

O cenário aqui é inspirado na coleta de grãos no agronegócio brasileiro: fazendas no Mato Grosso, Paraná, Goiás e outras regiões precisam ser visitadas por uma frota de caminhões (Toco, Truck, Bitrem) com restrições reais como estradas de terra intrafegáveis na época da chuva.

---

## Arquitetura

```
roteirizador/
├── models/          # Farm, Depot, Vehicle, Instance, Solution, Route
├── distances/       # Haversine (geográfico) e Euclidiana (Solomon)
├── instances/       # Gerador sintético + parser formato Solomon (.txt)
├── constraints/     # Capacidade, Janela de Tempo, Acesso a Estradas
├── solvers/         # SA, GA, ALNS + construção inicial gulosa
├── benchmark/       # Runner comparativo multi-solver/instância/seed
└── visualization/   # Folium interativo (geo) e matplotlib (Solomon)
```

---

## Algoritmos

| Solver | Sigla | Descrição |
|--------|-------|-----------|
| Simulated Annealing | **SA** | Metaheurística baseada em resfriamento simulado |
| Genetic Algorithm | **GA** | Algoritmo evolutivo com crossover e mutação sobre permutações |
| Adaptive Large Neighborhood Search | **ALNS** | Destruição e reparo adaptativo com seleção de operadores por bandit |

Todos partem de uma **solução construtiva gulosa** e compartilham a mesma interface `Solver`.

---

## Resultados de Benchmark

Benchmark com instâncias Solomon (100 clientes), 5 seeds, 30s por run:

| Solver | Instância | Best Obj | Mean Obj | Std  | Vehicles | Feasibility |
|--------|-----------|----------|----------|------|----------|-------------|
| **ALNS** | c101  | **828.9**  | 828.9  | 0.0  | 10.0 | 100% |
| GA       | c101  | 922.4      | 962.7  | 22.3 | 12.2 | 100% |
| SA       | c101  | 1010.3     | 1010.3 | 0.0  | 12.0 | 100% |
| **ALNS** | r101  | **1653.6** | 1667.4 | 12.4 | 20.2 | 100% |
| GA       | r101  | 1867.1     | 1906.0 | 31.3 | 22.2 | 100% |
| SA       | r101  | 2016.3     | 2018.5 | 1.3  | 23.0 | 100% |
| **ALNS** | rc101 | **1670.0** | 1685.8 | 11.0 | 16.8 | 100% |
| GA       | rc101 | 1929.9     | 1962.7 | 31.6 | 19.6 | 100% |
| SA       | rc101 | 2176.7     | 2190.0 | 6.9  | 20.0 | 100% |

**ALNS domina em todos os conjuntos** — melhor objetivo, baixíssima variância, sempre factível. O GA é mais variável entre seeds mas supera o SA em qualidade. O SA converge rápido (bom baseline), porém tende a ficar preso em ótimos locais.

---

## Instâncias

**Sintéticas:** fazendas em clusters gaussianos dentro de bounding boxes reais do Brasil, frota heterogênea, sazonalidade de estradas e janelas de tempo distribuídas num horizonte de 30 dias.

**Solomon:** formato padronizado [Solomon (1987)](http://web.cba.neu.edu/~msolomon/problems.htm), referência clássica para comparação de resultados na literatura de VRPTW.

| Região | Localização |
|--------|-------------|
| `mato_grosso` | MT — maior produtor de soja do Brasil |
| `parana` | PR — polo de soja e milho |
| `goias` | GO — cerrado produtivo |
| `mato_grosso_do_sul` | MS — pecuária e grãos |
| `bahia_oeste` | BA — Matopiba (nova fronteira agrícola) |

---

## Contexto Acadêmico

O VRPTW é NP-Hard — não existe algoritmo polinomial capaz de resolvê-lo otimamente para instâncias grandes — o que motiva o uso de metaheurísticas. Este projeto implementa e compara três abordagens clássicas, validadas contra os benchmarks Solomon e instâncias sintéticas do agronegócio brasileiro.

---

## Instalação e Uso

```bash
pip install -e .

python scripts/generate_instances.py --sizes 25 50 100 --region parana --season rainy
python scripts/run_solver.py --solver ALNS --instance solomon --solomon-file data/solomon/C101.txt --time 60 --visualize
python scripts/run_benchmark.py --solomon-dir data/solomon --farm-sizes 25 50 --time 30
pytest tests/ -v
```
